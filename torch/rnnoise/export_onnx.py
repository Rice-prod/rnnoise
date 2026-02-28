"""
/* Copyright (c) 2024 Jean-Marc Valin */
/*
   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions
   are met:

   - Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

   - Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
   ``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
   LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
   A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER
   OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
   EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
   PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
   PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
   LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
   NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
   SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/
"""

import os
import sys
import argparse

import torch
from torch import nn

sys.path.append(os.path.dirname(__file__))
import rnnoise

description = """
Export a trained RNNoise PyTorch checkpoint to ONNX format for per-frame
stateful inference.

The exported model accepts a single feature frame together with explicit
recurrent states and returns the denoising gains, VAD probability, and the
updated states.  This matches the per-frame processing used in
examples/rnnoise_demo.c / src/denoise.c.

Input tensors
-------------
features   : (1, 1, 65)  – NB_FEATURES per frame
conv1_buf  : (1, 65, 2)  – sliding input buffer for the first Conv1d layer
conv2_buf  : (1, C, 2)   – sliding input buffer for the second Conv1d layer
               where C = cond_size (default 128)
gru1_h     : (1, 1, G)   – GRU-1 hidden state, G = gru_size (default 384)
gru2_h     : (1, 1, G)   – GRU-2 hidden state
gru3_h     : (1, 1, G)   – GRU-3 hidden state

Output tensors
--------------
gain            : (1, 1, 32)  – per-band gain (NB_BANDS = 32)
vad             : (1, 1, 1)   – voice-activity probability
new_conv1_buf   : (1, 65, 2)
new_conv2_buf   : (1, C, 2)
new_gru1_h      : (1, 1, G)
new_gru2_h      : (1, 1, G)
new_gru3_h      : (1, 1, G)
"""

class RNNoisePerFrame(nn.Module):
    """Stateful per-frame wrapper around the batch RNNoise model.

    Conv1d layers (kernel_size=3, padding='valid') need a 2-frame context
    buffer so that each forward call processes exactly one new feature frame.
    GRU hidden states are passed in and out explicitly.
    """

    def __init__(self, base_model: rnnoise.RNNoise):
        super().__init__()
        self.conv1      = base_model.conv1
        self.conv2      = base_model.conv2
        self.gru1       = base_model.gru1
        self.gru2       = base_model.gru2
        self.gru3       = base_model.gru3
        self.dense_out  = base_model.dense_out
        self.vad_dense  = base_model.vad_dense

    def forward(self, features, conv1_buf, conv2_buf,
                gru1_h, gru2_h, gru3_h):
        # features  : (1, 1, 65)
        # conv1_buf : (1, 65, 2)   last two input frames
        # conv2_buf : (1, C,  2)   last two conv1 output frames

        # ---- Conv1 ----
        # Concatenate history + current frame along time axis → (1, 65, 3)
        x1_in  = torch.cat([conv1_buf, features.permute(0, 2, 1)], dim=2)
        x1_out = torch.tanh(self.conv1(x1_in))          # (1, C, 1)
        new_conv1_buf = x1_in[:, :, 1:]                 # (1, 65, 2)

        # ---- Conv2 ----
        x2_in  = torch.cat([conv2_buf, x1_out], dim=2)  # (1, C, 3)
        x2_out = torch.tanh(self.conv2(x2_in))          # (1, G, 1)
        new_conv2_buf = x2_in[:, :, 1:]                 # (1, C, 2)

        # ---- GRUs ----
        tmp       = x2_out.permute(0, 2, 1)             # (1, 1, G)
        gru1_out, new_gru1_h = self.gru1(tmp,      gru1_h)
        gru2_out, new_gru2_h = self.gru2(gru1_out, gru2_h)
        gru3_out, new_gru3_h = self.gru3(gru2_out, gru3_h)

        # ---- Output heads ----
        out_cat = torch.cat([tmp, gru1_out, gru2_out, gru3_out], dim=-1)
        gain = torch.sigmoid(self.dense_out(out_cat))   # (1, 1, 32)
        vad  = torch.sigmoid(self.vad_dense(out_cat))   # (1, 1, 1)

        return gain, vad, new_conv1_buf, new_conv2_buf, \
               new_gru1_h, new_gru2_h, new_gru3_h


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=description,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('weightfile', type=str,
                        help='path to PyTorch checkpoint (.pth)')
    parser.add_argument('output', type=str,
                        help='output path for the ONNX file (e.g. rnnoise.onnx)')
    parser.add_argument('--opset', type=int, default=18,
                        help='ONNX opset version (default: 18)')
    args = parser.parse_args()

    print(f"Loading checkpoint from {args.weightfile} ...")
    checkpoint = torch.load(args.weightfile, map_location='cpu')

    model_args   = checkpoint.get('model_args',   ())
    model_kwargs = checkpoint.get('model_kwargs', {})
    base_model   = rnnoise.RNNoise(*model_args, **model_kwargs)
    base_model.load_state_dict(checkpoint['state_dict'], strict=False)
    base_model.eval()

    cond_size = base_model.cond_size
    gru_size  = base_model.gru_size
    input_dim = base_model.input_dim

    frame_model = RNNoisePerFrame(base_model)
    frame_model.eval()

    # Dummy tensors for tracing
    features  = torch.zeros(1, 1, input_dim)
    conv1_buf = torch.zeros(1, input_dim,  2)
    conv2_buf = torch.zeros(1, cond_size,  2)
    gru1_h    = torch.zeros(1, 1, gru_size)
    gru2_h    = torch.zeros(1, 1, gru_size)
    gru3_h    = torch.zeros(1, 1, gru_size)

    input_names  = ['features', 'conv1_buf', 'conv2_buf',
                    'gru1_h', 'gru2_h', 'gru3_h']
    output_names = ['gain', 'vad', 'new_conv1_buf', 'new_conv2_buf',
                    'new_gru1_h', 'new_gru2_h', 'new_gru3_h']

    print(f"Exporting ONNX model to {args.output} (opset {args.opset}) ...")
    torch.onnx.export(
        frame_model,
        (features, conv1_buf, conv2_buf, gru1_h, gru2_h, gru3_h),
        args.output,
        input_names=input_names,
        output_names=output_names,
        opset_version=args.opset,
        do_constant_folding=True,
        dynamic_axes={name: {0: 'batch'} for name in input_names + output_names},
    )
    print("Done.")
    print(f"  cond_size = {cond_size}, gru_size = {gru_size}, input_dim = {input_dim}")
    print("Run with:")
    print(f"  python examples/rnnoise_demo.py --model {args.output} "
          "<noisy.pcm> <denoised.pcm>")

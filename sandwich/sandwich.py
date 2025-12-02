# convlstm_unet_hybrid.py
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------
# ConvLSTMCell with optional stride (so spatial downsampling happens in-layer)
# ---------------------------
class ConvLSTMCell(nn.Module):
    def __init__(self, in_channels, hidden_channels, kernel_size=3, padding=1, stride=1):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.stride = stride
        # conv combines input and previous hidden -> 4 * hidden (i,f,o,g)
        self.conv = nn.Conv2d(in_channels + hidden_channels,
                              4 * hidden_channels,
                              kernel_size=kernel_size,
                              padding=padding,
                              stride=1,  # this is what downsamples spatially
                              bias=True)
    def forward(self, x, hidden):
        """
        x: (B, C_in, H_in, W_in)
        hidden: tuple (h_prev, c_prev)
            h_prev: (B, hidden_channels, H_out, W_out) where H_out = H_in // stride
        """
        h_prev, c_prev = hidden
        # if stride > 1, we need to downsample x to match h_prev spatial dims BEFORE concat
        if self.stride > 1:
            x_ds = F.avg_pool2d(x, kernel_size=self.stride, stride=self.stride)  # simple downsample
        else:
            x_ds = x

        combined = torch.cat([x_ds, h_prev], dim=1)  # along channel
        conv_out = self.conv(combined)

        cc_i, cc_f, cc_o, cc_g = torch.chunk(conv_out, 4, dim=1)
        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)
        o = torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)

        c_next = f * c_prev + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next

# ---------------------------
# Multi-layer ConvLSTM encoder (returns per-layer final hidden states for skips)
# ---------------------------
class ConvLSTMEncoder(nn.Module):
    def __init__(self, input_channels, hidden_channels_list, kernel_size=3, strides=None):
        """
        hidden_channels_list: list of hidden channels per layer, e.g. [16,32,64]
        strides: list of stride per layer, e.g. [1,2,2] -> spatial downsampling per layer
        """
        super().__init__()
        self.num_layers = len(hidden_channels_list)
        if strides is None:
            strides = [1] * self.num_layers
        assert len(strides) == self.num_layers

        layers = []
        for i, hid in enumerate(hidden_channels_list):
            in_ch = input_channels if i == 0 else hidden_channels_list[i-1]
            layers.append(ConvLSTMCell(in_ch, hid, kernel_size=kernel_size, padding=kernel_size//2, stride=strides[i]))
        self.layers = nn.ModuleList(layers)
        self.strides = strides

    def forward(self, x):
        """
        x: (B, T, C, H, W)
        returns:
            outputs: stacked outputs across time of last layer (B, T, C_last, H_last, W_last)
            final_hiddens: list of h_final per layer (len = num_layers), each (B, hid, H_layer, W_layer)
        """
        B, T, C, H, W = x.shape

        # compute spatial sizes per layer
        sizes = []
        curr_H, curr_W = H, W
        sizes.append((curr_H, curr_W))
        for s in self.strides[1:]:
            curr_H = curr_H // s if s > 1 else curr_H
            curr_W = curr_W // s if s > 1 else curr_W
            sizes.append((curr_H, curr_W))

        # init hidden states per layer with correct spatial size
        h_states = []
        c_states = []
        for i, hid in enumerate([l.hidden_channels for l in self.layers]):
            h_states.append(torch.zeros(B, hid, sizes[i][0], sizes[i][1], device=x.device))
            c_states.append(torch.zeros(B, hid, sizes[i][0], sizes[i][1], device=x.device))

        outputs = []
        # iterate time
        for t in range(T):
            x_t = x[:, t]  # (B, C, H, W)
            for i, cell in enumerate(self.layers):
                h_next, c_next = cell(x_t, (h_states[i], c_states[i]))
                h_states[i], c_states[i] = h_next, c_next
                # next layer input is the h_next (already possibly downsampled by cell)
                x_t = h_next
            outputs.append(h_next)  # last layer output at this timestep

        outputs = torch.stack(outputs, dim=1)  # (B, T, C_last, H_last, W_last)
        # final hidden states for skip connections (deep -> shallow)
        final_hiddens = h_states  # list: [layer0_h, layer1_h, layer2_h, ...] (shallow->deep)
        return outputs, final_hiddens

# ---------------------------
# U-Net decoder with skip connections
# ---------------------------
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.net(x)

class UpConcat(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        # upsample by factor 2
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = ConvBlock(out_ch + skip_ch, out_ch)
    def forward(self, x, skip):
        x = self.up(x)
        # if spatial mismatch due to odd sizes, center crop skip
        if x.shape[-2:] != skip.shape[-2:]:
            # simple center crop skip to x size
            _, _, h, w = x.shape
            _, _, hs, ws = skip.shape
            start_h = (hs - h)//2
            start_w = (ws - w)//2
            skip = skip[:, :, start_h:start_h+h, start_w:start_w+w]
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)

class UNetDecoder(nn.Module):
    def __init__(self, encoder_channels, decoder_channels, out_ch=1):
        """
        encoder_channels: list [ch_layer0, ch_layer1, ch_layer2] (shallow -> deep)
        decoder_channels: list of channels for decoder stages (from bottleneck down)
        Example:
            encoder_channels = [16,32,64]
            decoder_channels = [64,32,16]
        """
        super().__init__()
        # decoder expects bottleneck channel = encoder_channels[-1]
        self.up1 = UpConcat(in_ch=decoder_channels[0], skip_ch=encoder_channels[-2], out_ch=decoder_channels[1]) # up from bottleneck to level2
        self.up2 = UpConcat(in_ch=decoder_channels[1], skip_ch=encoder_channels[-3], out_ch=decoder_channels[2])
        # maybe one more if encoder has more levels; adapt if needed
        self.final_conv = nn.Conv2d(decoder_channels[2], out_ch, kernel_size=1)

    def forward(self, bottleneck, skips):
        # skips: list [layer0_h, layer1_h, layer2_h] shallow->deep
        # we expect at least 3 layers for this decoder
        # re-order skips to deep->shallow for concatenation convenience
        # but UpConcat uses provided skip per stage
        # Stage mapping:
        #  bottleneck (deepest) -> up1 concat with skips[-2] (one level up)
        x = bottleneck
        x = self.up1(x, skips[-2])  # skips[-2] corresponds to encoder layer 1
        x = self.up2(x, skips[-3])  # skips[-3] corresponds to encoder layer 0
        out = self.final_conv(x)
        return out

# ---------------------------
# Full model combining encoder + decoder
# ---------------------------
class FloodConvLSTM_UNetHybrid(nn.Module):
    def __init__(self, in_channels=3, hidden_channels=[16,32,64], strides=[1,2,2]):
        """
        hidden_channels: channels per convlstm layer (shallow->deep)
        strides: spatial stride per convlstm layer
        """
        super().__init__()
        assert len(hidden_channels) == len(strides)
        self.encoder = ConvLSTMEncoder(input_channels=in_channels,
                                       hidden_channels_list=hidden_channels,
                                       kernel_size=3,
                                       strides=strides)
        # decoder channels mirror the encoder in a simple way
        decoder_ch = list(reversed(hidden_channels))  # e.g. [64,32,16]
        # For UNetDecoder we pass encoder_channels as shallow->deep
        self.decoder = UNetDecoder(encoder_channels=hidden_channels, decoder_channels=decoder_ch, out_ch=1)

    def forward(self, x):
        """
        x: (B, T, C, H, W)
        returns logits: (B, 1, H, W) - note final may be same or upsampled depending on strides
        """
        outputs, final_hiddens = self.encoder(x)  # outputs: (B,T,C_last,H_last,W_last), final_hiddens: list shallow->deep
        # take bottleneck as last layer's last timestep output (already downsampled)
        bottleneck = outputs[:, -1]  # (B, C_last, H_b, W_b)
        # pass decoder: decoder expects skips list shallow->deep
        logits_down = self.decoder(bottleneck, final_hiddens)  # this will be at some spatial size
        # If strides reduced spatial dims, upsample to original H,W
        # Determine original H,W from x
        H_orig, W_orig = x.shape[-2], x.shape[-1]
        if logits_down.shape[-2:] != (H_orig, W_orig):
            logits = F.interpolate(logits_down, size=(H_orig, W_orig), mode='bilinear', align_corners=False)
        else:
            logits = logits_down
        return logits  # logits (no sigmoid)



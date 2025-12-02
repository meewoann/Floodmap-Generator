# floodconv/convlstm.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvLSTMCell(nn.Module):
    def __init__(self, input_channels, hidden_channels, kernel_size, padding):
        super().__init__()

        self.input_channels = input_channels
        self.hidden_channels = hidden_channels

        self.conv = nn.Conv2d(
            input_channels + hidden_channels,
            4 * hidden_channels,
            kernel_size,
            padding=padding
        )

    def forward(self, x, hidden):
        h_prev, c_prev = hidden
        combined = torch.cat([x, h_prev], dim=1)
        conv_output = self.conv(combined)

        cc_i, cc_f, cc_o, cc_g = torch.chunk(conv_output, 4, dim=1)

        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)
        o = torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)

        c_next = f * c_prev + i * g
        h_next = o * torch.tanh(c_next)

        return h_next, c_next


class ConvLSTM(nn.Module):
    def __init__(self, input_channels, hidden_channels_list, kernel_size=3):
        super().__init__()

        padding = kernel_size // 2
        layers = []
        for i, hidden_channels in enumerate(hidden_channels_list):
            in_channels = input_channels if i == 0 else hidden_channels_list[i - 1]
            layers.append(
                ConvLSTMCell(in_channels, hidden_channels, kernel_size, padding)
            )
        self.layers = nn.ModuleList(layers)

    def forward(self, x):
        # x shape: (B, T, C, H, W)
        B, T, C, H, W = x.shape

        h_states = []
        c_states = []
        for cell in self.layers:
            h_states.append(torch.zeros(B, cell.hidden_channels, H, W, device=x.device))
            c_states.append(torch.zeros(B, cell.hidden_channels, H, W, device=x.device))

        outputs = []

        for t in range(T):
            x_t = x[:, t]

            for i, cell in enumerate(self.layers):
                h_next, c_next = cell(x_t, (h_states[i], c_states[i]))
                h_states[i], c_states[i] = h_next, c_next
                x_t = h_next

            outputs.append(h_next)

        return torch.stack(outputs, dim=1)   # (B, T, C_last, H, W)

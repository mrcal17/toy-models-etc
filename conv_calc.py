"""
Quick conv shape calculator. Run interactively or call the functions directly.

Conv2d:           output = floor((input + 2*padding - kernel_size) / stride) + 1
ConvTranspose2d:  output = (input - 1) * stride - 2*padding + kernel_size + output_padding
MaxPool2d (k=s):  output = floor(input / kernel_size)
"""


def conv2d(input_size, kernel_size, stride=1, padding=0):
    return (input_size + 2 * padding - kernel_size) // stride + 1


def convtranspose2d(input_size, kernel_size, stride=1, padding=0, output_padding=0):
    return (input_size - 1) * stride - 2 * padding + kernel_size + output_padding


def maxpool2d(input_size, kernel_size=2):
    return input_size // kernel_size


def trace(layers, input_size):
    """
    Trace a chain of layers. Each layer is a tuple:
        ('conv', k, s, p)
        ('convt', k, s, p)              # transposed conv
        ('convt', k, s, p, op)          # transposed conv with output_padding
        ('pool', k)
    Prints the spatial size after each step.
    """
    size = input_size
    print(f"input: {size}")
    for layer in layers:
        kind = layer[0]
        if kind == 'conv':
            _, k, s, p = layer
            size = conv2d(size, k, s, p)
            print(f"  conv     k={k} s={s} p={p}  -> {size}")
        elif kind == 'convt':
            if len(layer) == 4:
                _, k, s, p = layer
                op = 0
            else:
                _, k, s, p, op = layer
            size = convtranspose2d(size, k, s, p, op)
            print(f"  convt    k={k} s={s} p={p} op={op}  -> {size}")
        elif kind == 'pool':
            _, k = layer
            size = maxpool2d(size, k)
            print(f"  pool     k={k}  -> {size}")
        else:
            raise ValueError(f"unknown layer kind: {kind}")
    print(f"output: {size}")
    return size


if __name__ == '__main__':
    # Example: the diffusion UNet down path on 28x28
    print("UNet down path:")
    trace([
        ('conv', 3, 1, 1),
        ('pool', 2),
        ('conv', 3, 1, 1),
        ('pool', 2),
        ('conv', 3, 1, 1),
    ], input_size=28)

    print()
    print("UNet up path:")
    trace([
        ('convt', 4, 2, 1),
        ('convt', 4, 2, 1),
        ('conv', 3, 1, 1),
    ], input_size=7)

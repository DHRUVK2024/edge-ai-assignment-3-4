"""Select a unique native Espressif USB device or verify a unique protocol model."""
import argparse
import sys

from serial import SerialException
from serial.tools.list_ports import comports

from board_link import Board


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--usb-only', action='store_true')
    mode.add_argument('--model')
    args = parser.parse_args()
    candidates = [port for port in comports() if port.vid == 0x303A]
    matched = []
    for port in candidates:
        if args.usb_only:
            matched.append(port.device)
            continue
        try:
            board = Board(port.device)
            try:
                info = board.info()
                if info['model'] != args.model or info['psram_size'] <= 0:
                    raise RuntimeError(f'unexpected model or PSRAM capacity: {info}')
                matched.append(port.device)
            finally:
                board.close()
        except (SerialException, RuntimeError, TimeoutError) as exc:
            print(f'{port.device}: {exc}', file=sys.stderr)
    if len(matched) != 1:
        sys.exit(f'Expected one matching native ESP32 USB device, found {matched}')
    print(matched[0])


if __name__ == '__main__':
    main()

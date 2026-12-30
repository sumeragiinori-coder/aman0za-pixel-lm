"""Text <-> pixel codec for AMAN0ZA PixelLM.

A "pixel" is 3 bytes (R, G, B). Text is UTF-8 encoded and packed into pixels.

Differences from the original Pixel (Summer110622/Pixel):
  * Character-aligned packing: a character of <=3 bytes never straddles two
    pixels. Japanese kana/kanji are 3 bytes in UTF-8, so 1 char == 1 pixel.
    Free slots are filled with PAD (0xFF), which never appears in UTF-8.
  * Control pixels: bytes 0xF8-0xFF never occur in valid UTF-8, so pixels that
    start with 0xFE are free to use as role / end-of-turn markers.
"""
from __future__ import annotations

import numpy as np

PAD = 0xFF          # filler byte inside a pixel (never valid UTF-8)
CTRL = 0xFE         # first byte of a control pixel

# control pixels: (0xFE, 0x00, id)
BOS = (CTRL, 0x00, 0x01)        # start of document
SYSTEM = (CTRL, 0x00, 0x02)     # start of system turn
USER = (CTRL, 0x00, 0x03)       # start of user turn
ASSISTANT = (CTRL, 0x00, 0x04)  # start of assistant turn
EOT = (CTRL, 0x00, 0x05)        # end of turn / end of document

ROLE_PIXELS = {"system": SYSTEM, "user": USER, "assistant": ASSISTANT}


def pack_text(text: str, aligned: bool = True) -> np.ndarray:
    """Encode text to an (N, 3) uint8 array of pixels."""
    if not aligned:  # original Pixel behaviour (pad only the tail)
        raw = text.encode("utf-8")
        raw += bytes([PAD]) * ((-len(raw)) % 3)
        return np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).copy()

    out = bytearray()
    for ch in text:
        b = ch.encode("utf-8")
        room = 3 - (len(out) % 3)
        if len(b) <= 3 and len(b) > room:
            out += bytes([PAD]) * room   # start this char on a fresh pixel
        out += b                         # 4-byte chars (emoji) may straddle
    out += bytes([PAD]) * ((-len(out)) % 3)
    return np.frombuffer(bytes(out), dtype=np.uint8).reshape(-1, 3).copy()


def is_control(px) -> bool:
    return int(px[0]) == CTRL


def unpack_pixels(pixels, stop_at_eot: bool = True) -> str:
    """Decode pixels back to text. Control pixels are dropped."""
    out = bytearray()
    for px in np.asarray(pixels, dtype=np.uint8).reshape(-1, 3):
        if is_control(px):
            if stop_at_eot and tuple(int(v) for v in px) == EOT:
                break
            continue
        out += bytes(int(v) for v in px if v != PAD)
    return out.decode("utf-8", errors="replace")


def ctrl(px: tuple) -> np.ndarray:
    return np.array([px], dtype=np.uint8)


def format_chat(messages: list[dict], add_generation_prompt: bool = True):
    """Build pixels for a chat.

    Returns (pixels, loss_mask). loss_mask is 1 on pixels the model should
    learn to produce (assistant text + its EOT), used for SFT.
    """
    parts, masks = [ctrl(BOS)], [np.zeros(1, np.uint8)]
    for m in messages:
        role = m["role"]
        head = ctrl(ROLE_PIXELS[role])
        body = pack_text(m["content"])
        tail = ctrl(EOT)
        learn = 1 if role == "assistant" else 0
        parts += [head, body, tail]
        masks += [np.zeros(1, np.uint8),
                  np.full(len(body), learn, np.uint8),
                  np.full(1, learn, np.uint8)]
    if add_generation_prompt:
        parts.append(ctrl(ASSISTANT))
        masks.append(np.zeros(1, np.uint8))
    return np.concatenate(parts), np.concatenate(masks)


class StreamDecoder:
    """Incrementally decode generated pixels into text (for streaming)."""

    def __init__(self):
        self.buf = bytearray()

    def push(self, px) -> str:
        if not is_control(px):
            self.buf += bytes(int(v) for v in px if v != PAD)
        # emit the longest prefix that is valid UTF-8 (keep <=3 trailing
        # bytes that may be an unfinished character)
        for cut in range(len(self.buf), max(-1, len(self.buf) - 4), -1):
            try:
                s = self.buf[:cut].decode("utf-8")
            except UnicodeDecodeError:
                continue
            self.buf = self.buf[cut:]
            return s
        # broken bytes in the middle: replace them and move on
        cut = len(self.buf) - 3
        s = self.buf[:cut].decode("utf-8", errors="replace")
        self.buf = self.buf[cut:]
        return s

    def flush(self) -> str:
        s = self.buf.decode("utf-8", errors="replace")
        self.buf = bytearray()
        return s

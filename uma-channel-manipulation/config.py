"""Enable physical microphones by number; changes apply on the next umastart."""

# Physical layout, viewed as in the microphone diagram:
#  8   7  10   9
#  6   5  12  11
#  4   3  14  13
#  2   1  16  15
# Keep all 16 entries; use True for ON and False for OFF.

CHANNEL_ENABLED = {
    1: True,
    2: True,
    3: True,
    4: True,
    5: True,
    6: True,
    7: True,
    8: True,
    9: True,
    10: True,
    11: True,
    12: True,
    13: True,
    14: True,
    15: True,
    16: True,
}

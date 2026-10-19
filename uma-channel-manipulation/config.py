"""Enable physical microphones by number; changes apply on the next umastart."""

# Physical layout, viewed as in the microphone diagram:
#  8   7  10   9
#  6   5  12  11
#  4   3  14  13
#  2   1  16  15
# Keep all 16 entries; use True for ON and False for OFF.

CHANNEL_ENABLED = {
    1: False,
    2: False,
    3: True,
    4: False,
    5: True,
    6: False,
    7: False,
    8: False,
    9: False,
    10: False,
    11: False,
    12: True,
    13: False,
    14: True,
    15: False,
    16: False,
}

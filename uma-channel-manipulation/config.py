"""마이크 그림의 번호 그대로 설정하세요. True = ON, False = OFF.

    8 ── 7 ── 10 ── 9
    6 ── 5 ── 12 ── 11
    4 ── 3 ── 14 ── 13
    2 ── 1 ── 16 ── 15

저장 후 umastart를 실행하면 적용됩니다. 녹음 중 수정은 다음 녹음부터 적용됩니다.
번호 1~16을 모두 유지하고 True 또는 False만 사용하세요.
"""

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

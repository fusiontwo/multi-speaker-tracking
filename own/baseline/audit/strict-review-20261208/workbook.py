"""Export the audited full-precision CSVs as a filterable, presentation-precision workbook."""
from datetime import datetime

import xlsxwriter

from build import HERE, MODELS, ROOT, read_csv


def export():
    metrics = read_csv(HERE / "metrics.csv")
    book = xlsxwriter.Workbook(HERE / "paper-vs-implementation.xlsx", {"strings_to_urls": False})
    book.set_properties({"title": "베이스라인 발표값과 구현값 전수 대조", "created": datetime(2026, 12, 8)})
    title = book.add_format({"bold": True, "font_size": 16, "font_color": "#18354F"})
    note = book.add_format({"text_wrap": True, "valign": "top"})
    header = book.add_format({"bg_color": "#21485F", "font_color": "#FFFFFF", "bold": True, "text_wrap": True})
    number = book.add_format({"num_format": "0.######"})
    outside = book.add_format({"bg_color": "#FDE8DF", "font_color": "#823717"})
    def sheet(name, subtitle, columns, records):
        ws = book.add_worksheet(name)
        ws.write(0, 0, name, title)
        ws.merge_range(1, 0, 1, len(columns)-1, subtitle, note)
        ws.set_row(1, 34)
        for j, (key, caption, width, numeric) in enumerate(columns):
            ws.write(3, j, caption, header)
            ws.set_column(j, j, width)
            for i, row in enumerate(records, 4):
                val = row[key]
                if val == "":
                    continue
                if numeric:
                    ws.write_number(i, j, float(val), number)
                else:
                    ws.write_string(i, j, str(val))
            if key.startswith("excess_"):
                ws.conditional_format(4, j, len(records)+3, j, {"type": "cell", "criteria": ">", "value": 0, "format": outside})
        ws.autofilter(3, 0, 3 + len(records), len(columns)-1)
        ws.freeze_panes(4, 2)
    columns = [
        ("dataset", "데이터셋", 32, False), ("condition", "조건", 64, False),
        ("metric", "지표", 39, False), ("unit", "단위", 14, False),
        ("paper", "발표값", 15, True), ("A", "구현 A", 15, True), ("B", "구현 B", 15, True),
        ("abs_error_A", "절대차 A", 15, True), ("abs_error_B", "절대차 B", 15, True),
        ("tolerance", "등록 공차", 12, True), ("excess_A", "초과분 A", 15, True), ("excess_B", "초과분 B", 15, True),
        ("condition_numeric", "조건 수치 판정", 21, False), ("status", "Strict 상태", 25, False),
        ("approved", "승인 범위 (1/0)", 17, False), ("registration", "프로토콜 등록", 29, False),
        ("source_table", "발표 위치", 30, False), ("source_url", "발표 출처", 64, False),
        ("component_A", "별도 구현 A", 16, False), ("component_B", "별도 구현 B", 16, False),
        ("component_track", "별도 구현 경로", 48, False), ("next_action", "남은 확인·실행", 78, False),
        ("condition_id", "조건 ID", 34, False)]
    for m, (name, _) in MODELS.items():
        sheet(name, "단일 호스트의 두 설치. 빈칸은 최종값 또는 공차 미등록. 화면은 소수점 6자리이며 원 정밀값과 판정 근거는 metrics.csv에 있다.",
              columns, [r for r in metrics if r["model"] == m])
    fields = [("dataset", "데이터셋", 23, False), ("task", "과제", 12, False), ("metric", "지표", 26, False),
              ("unit", "단위", 10, False), ("paper_value", "발표값", 15, True), ("reproduced_A", "구현 A", 15, True),
              ("reproduced_B", "구현 B", 15, True), ("status", "상태", 18, False),
              ("current_dependencies", "남은 자료", 82, False)]
    sheet("Gemma 24셀", "PhaseCoder Table 3 spatial SFT. 126조건과 별도 집계.", fields, read_csv(ROOT/"FINAL_GEMMA_METRICS.csv"))
    book.close()


if __name__ == "__main__":
    export()

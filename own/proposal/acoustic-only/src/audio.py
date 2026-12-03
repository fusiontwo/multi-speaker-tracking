"""Read samples fully inside the half-open oracle interval."""
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
import soundfile as sf

def read(path,row,fs):
    start = int((Decimal(str(row["start_time"]))*fs).to_integral_value(rounding=ROUND_CEILING))
    end = int((Decimal(str(row["end_time"]))*fs).to_integral_value(rounding=ROUND_FLOOR))
    with sf.SoundFile(path) as f:
        if f.samplerate!=fs or f.channels!=1 or not 0 <= start < end <= len(f):
            raise ValueError(f"Invalid audio interval {path} {start}:{end}")
        f.seek(start)
        return f.read(end-start,dtype="float32")

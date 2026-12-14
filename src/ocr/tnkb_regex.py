import re

TNKB_PATTERN = re.compile(r"^[A-Z]{1,2}\s\d{1,4}\s[A-Z]{1,3}$")

DIGIT_TO_LETTER = {
    "0": "O",
    "1": "I",
    "2": "Z",
    "4": "A",
    "5": "S",
    "6": "G",
    "7": "T",
    "8": "B",
}

LETTER_TO_DIGIT = {
    "O": "0",
    "Q": "0",
    "D": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "A": "4",
    "S": "5",
    "G": "6",
    "T": "7",
    "B": "8",
}


def _convert_to_letters(segment: str) -> tuple[str, int]:
    """Konversi segmen menjadi huruf dan hitung jumlah karakter yang dikoreksi."""
    chars = []
    fixes = 0
    for ch in segment:
        if ch.isalpha():
            chars.append(ch)
        elif ch in DIGIT_TO_LETTER:
            chars.append(DIGIT_TO_LETTER[ch])
            fixes += 1
        else:
            return "", 999
    return "".join(chars), fixes


def _convert_to_digits(segment: str) -> tuple[str, int]:
    """Konversi segmen menjadi angka dan hitung jumlah karakter yang dikoreksi."""
    chars = []
    fixes = 0
    for ch in segment:
        if ch.isdigit():
            chars.append(ch)
        elif ch in LETTER_TO_DIGIT:
            chars.append(LETTER_TO_DIGIT[ch])
            fixes += 1
        else:
            return "", 999
    return "".join(chars), fixes


def clean_tnkb_text(raw_text: str) -> str:
    """
    Membersihkan teks mentah OCR menjadi format standar TNKB Indonesia.
    Contoh: '8 1234 E0' -> 'B 1234 EO', 'L I84Z AB' -> 'L 1842 AB'
    """
    if not raw_text:
        return ""

    # Hapus pola tanggal masa berlaku pajak jika ikut terbaca di akhir (misal: 08.28 atau 11-29)
    cleaned = re.sub(r"\b\d{2}[.\-/]\d{2}\b", "", raw_text.upper())
    compact = re.sub(r"[^A-Z0-9]", "", cleaned)

    if len(compact) < 3:
        return compact

    best_candidate = None
    lowest_fixes = 999

    # Cari pemecahan terbaik untuk [1-2 huruf wilayah] [1-4 angka] [1-3 huruf seri]
    for prefix_len in (1, 2):
        for suffix_len in (1, 2, 3):
            number_len = len(compact) - prefix_len - suffix_len
            if not (1 <= number_len <= 4):
                continue

            raw_prefix = compact[:prefix_len]
            raw_number = compact[prefix_len : prefix_len + number_len]
            raw_suffix = compact[prefix_len + number_len :]

            prefix, fix_p = _convert_to_letters(raw_prefix)
            number, fix_n = _convert_to_digits(raw_number)
            suffix, fix_s = _convert_to_letters(raw_suffix)

            total_fixes = fix_p + fix_n + fix_s
            if total_fixes >= 999 or number.startswith("0"):
                continue

            formatted = f"{prefix} {number} {suffix}"
            if TNKB_PATTERN.match(formatted) and total_fixes < lowest_fixes:
                lowest_fixes = total_fixes
                best_candidate = formatted

    return best_candidate if best_candidate else compact
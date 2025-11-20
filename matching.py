import re
import time
from io import BytesIO
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

# ==========================
# CARAT RANGE TABLES (SEPARATE FOR ROUND AND FANCY)
# ==========================

# ROUND SHAPE CARAT RANGE TABLE
CARAT_RANGE_TABLE_ROUND = {
    # Format: carat_value: (min_carat, max_carat)
    0.18: (0.180, 0.180),
    0.23: (0.230, 0.230),
    0.25: (0.250, 0.250),
    0.27: (0.270, 0.270),
    0.28: (0.280, 0.280),
    0.29: (0.290, 0.290),
    0.30: (0.300, 0.300),
    0.31: (0.300, 0.310),
    0.32: (0.300, 0.320),
    0.33: (0.300, 0.330),
    0.34: (0.300, 0.340),
    0.35: (0.350, 0.360),
    0.36: (0.350, 0.360),
    0.37: (0.350, 0.370),
    0.38: (0.350, 0.380),
    0.39: (0.350, 0.390),
    0.40: (0.400, 0.410),
    0.41: (0.400, 0.410),
    0.42: (0.400, 0.420),
    0.43: (0.400, 0.430),
    0.44: (0.400, 0.440),
    0.45: (0.450, 0.460),
    0.46: (0.450, 0.460),
    0.47: (0.450, 0.470),
    0.48: (0.450, 0.480),
    0.49: (0.450, 0.490),
    0.50: (0.500, 0.510),
    0.51: (0.500, 0.510),
    0.52: (0.500, 0.520),
    0.53: (0.500, 0.530),
    0.54: (0.500, 0.540),
    0.55: (0.550, 0.580),
    0.56: (0.550, 0.580),
    0.57: (0.550, 0.580),
    0.58: (0.550, 0.580),
    0.59: (0.550, 0.590),
    0.60: (0.600, 0.610),
    0.61: (0.600, 0.610),
    0.62: (0.600, 0.620),
    0.63: (0.600, 0.630),
    0.64: (0.600, 0.640),
    0.65: (0.650, 0.660),
    0.66: (0.650, 0.660),
    0.67: (0.650, 0.670),
    0.68: (0.650, 0.680),
    0.69: (0.650, 0.690),
    0.70: (0.700, 0.710),
    0.71: (0.700, 0.710),
    0.72: (0.700, 0.720),
    0.73: (0.700, 0.730),
    0.74: (0.700, 0.740),
    0.75: (0.750, 0.760),
    0.76: (0.750, 0.760),
    0.77: (0.750, 0.770),
    0.80: (0.800, 0.820),
    0.81: (0.800, 0.820),
    0.82: (0.800, 0.820),
    0.83: (0.800, 0.830),
    0.84: (0.800, 0.840),
    0.85: (0.850, 0.890),
    0.86: (0.850, 0.890),
    0.90: (0.900, 0.920),
    0.91: (0.900, 0.920),
    0.92: (0.900, 0.920),
    1.00: (1.000, 1.010),
    1.01: (1.010, 1.020),
    1.02: (1.010, 1.030),
    1.03: (1.010, 1.040),
    1.04: (1.010, 1.100),
    1.05: (1.030, 1.060),
    1.06: (1.030, 1.080),
    1.07: (1.030, 1.100),
    1.08: (1.030, 1.100),
    1.09: (1.030, 1.100),
    1.10: (1.030, 1.150),
    1.11: (1.080, 1.150),
    1.12: (1.080, 1.150),
    1.13: (1.080, 1.150),
    1.14: (1.080, 1.150),
    1.16: (1.080, 1.190),
    1.18: (1.080, 1.190),
    1.20: (1.200, 1.290),
    1.22: (1.200, 1.290),
    1.32: (1.300, 1.390),
    1.34: (1.300, 1.390),
    1.50: (1.500, 1.520),
    1.51: (1.500, 1.520),
    1.53: (1.520, 1.690),
    1.54: (1.520, 1.690),
    1.71: (1.700, 1.990),
    2.00: (2.000, 2.050),
    2.01: (2.000, 2.050),
    2.02: (2.000, 2.050),
    2.07: (2.010, 2.490),
    2.22: (2.010, 2.490),
    2.25: (2.010, 2.490)
}

# FANCY SHAPE CARAT RANGE TABLE
CARAT_RANGE_TABLE_FANCY = {
    # Format: carat_value: (min_carat, max_carat)
    0.30: (0.300, 0.340),
    0.31: (0.300, 0.340),
    0.32: (0.300, 0.340),
    0.38: (0.350, 0.390),
    0.40: (0.400, 0.440),
    0.41: (0.400, 0.440),
    0.42: (0.400, 0.440),
    0.50: (0.500, 0.590),
    0.51: (0.500, 0.590),
    0.52: (0.500, 0.590),
    0.53: (0.500, 0.590),
    0.55: (0.500, 0.590),
    0.58: (0.500, 0.590),
    0.61: (0.600, 0.690),
    0.62: (0.600, 0.690),
    0.66: (0.600, 0.690),
    0.70: (0.700, 0.790),
    0.71: (0.700, 0.790),
    0.72: (0.700, 0.790),
    0.85: (0.800, 0.890),
    0.90: (0.900, 0.940),
    1.00: (1.000, 1.190),
    1.01: (1.000, 1.190),
    1.02: (1.000, 1.190),
    1.03: (1.000, 1.190),
    1.04: (1.000, 1.190),
    1.05: (1.000, 1.190),
    1.06: (1.000, 1.190),
    1.08: (1.000, 1.190),
    1.10: (1.000, 1.190),
    1.11: (1.000, 1.190),
    1.15: (1.000, 1.190),
    1.50: (1.500, 1.690),
    1.51: (1.500, 1.690),
    1.52: (1.500, 1.690),
    1.65: (1.500, 1.690),
    2.00: (2.000, 2.990),
    2.01: (2.000, 2.990)
}

def get_carat_range(carat: float, shape: str) -> Tuple[float, float]:
    """
    Get carat range for a given carat value based on shape.
    
    Args:
        carat: Carat weight to lookup
        shape: "ROUND" or "FANCY"
    
    Returns:
        Tuple of (min_carat, max_carat)
    """
    carat_rounded = round(carat, 2)
    
    if shape == "ROUND":
        return CARAT_RANGE_TABLE_ROUND.get(carat_rounded, (carat, carat))
    else:  # FANCY
        return CARAT_RANGE_TABLE_FANCY.get(carat_rounded, (carat, carat))

# ==========================
# SORT_NO Priority Tables (SEPARATE FOR ROUND AND FANCY)
# ==========================

# ROUND SHAPE SORT_NO TABLE (Cut, Polish, Symm)
SORT_NO_TABLE_ROUND = {
    1: [("EX", "EX", "EX")],
    2: [("EX", "VG", "EX"), ("EX", "EX", "VG"), ("EX", "VG", "VG")],
    3: [("VG", "EX", "EX"), ("VG", "VG", "EX"), ("VG", "EX", "VG"), ("VG", "VG", "VG")],
    4: [("VG", "EX", "GD"), ("VG", "GD", "VG"), ("VG", "GD", "EX"), ("VG", "GD", "GD"), ("VG", "VG", "GD")],
    5: [("GD", "EX", "VG"), ("GD", "VG", "EX"), ("GD", "VG", "VG"), ("GD", "EX", "EX"), 
        ("GD", "VG", "GD"), ("GD", "GD", "VG"), ("GD", "EX", "GD"), ("GD", "GD", "EX"), ("GD", "GD", "GD")],
    6: [("GD", "VG", "FR"), ("GD", "EX", "FR"), ("GD", "GD", "FR"), ("GD", "FR", "FR"),
        ("GD", "FR", "EX"), ("GD", "FR", "VG"), ("GD", "FR", "GD")],
    7: [("FR", "FR", "FR"), ("FR", "EX", "VG"), ("FR", "VG", "EX"), ("FR", "EX", "GD"),
        ("FR", "GD", "EX"), ("FR", "VG", "GD"), ("FR", "GD", "VG"), ("FR", "EX", "FR"),
        ("FR", "VG", "FR"), ("FR", "GD", "FR"), ("FR", "FR", "EX"), ("FR", "FR", "VG"), ("FR", "FR", "GD")],
    9: [("PR", "EX", "GD"), ("PR", "EX", "FR")]
}

# FANCY SHAPE SORT_NO TABLE (Polish, Symm only - no Cut for fancy shapes)
SORT_NO_TABLE_FANCY = {
    1: [("EX", "EX"), ("EX", "VG"), ("VG", "EX")],  # Best quality
    2: [("VG", "VG"), ("VG", "GD"), ("GD", "VG")],  # Very Good quality  
    3: [("GD", "GD"), ("GD", "FR"), ("FR", "GD")]   # Good quality
}

# Reverse lookup: (cut, polish, symm) -> SORT_NO for ROUND
SORT_NO_LOOKUP_ROUND = {}
for sort_no, combinations in SORT_NO_TABLE_ROUND.items():
    for combo in combinations:
        SORT_NO_LOOKUP_ROUND[combo] = sort_no

# Reverse lookup: (polish, symm) -> SORT_NO for FANCY
SORT_NO_LOOKUP_FANCY = {}
for sort_no, combinations in SORT_NO_TABLE_FANCY.items():
    for combo in combinations:
        SORT_NO_LOOKUP_FANCY[combo] = sort_no

def get_sort_no(cut: str, polish: str, symm: str) -> int:
    """
    Get SORT_NO for a given cut/polish/symm combination.
    
    IMPORTANT: For fancy shapes, Cut is often blank (--).
    In this case, we calculate SORT_NO based on Polish and Symm only using FANCY table.
    
    Examples:
    - Cut=EX, Polish=EX, Symm=EX → SORT_NO 1 (ROUND)
    - Cut=--, Polish=EX, Symm=VG → SORT_NO 1 (FANCY)
    - Cut=--, Polish=VG, Symm=VG → SORT_NO 2 (FANCY)
    - Cut=--, Polish=GD, Symm=GD → SORT_NO 3 (FANCY)
    """
    cut_norm = normalize_grade_value(cut)
    polish_norm = normalize_grade_value(polish) 
    symm_norm = normalize_grade_value(symm)
    
    # If Cut is blank (fancy shapes), use Polish and Symm only with FANCY table
    if cut_norm == "":
        sort_no = SORT_NO_LOOKUP_FANCY.get((polish_norm, symm_norm), None)
        
        if sort_no is not None:
            return sort_no
        
        # Fallback for FANCY if not in table
        if polish_norm == "EX" and symm_norm == "EX":
            return 1
        elif (polish_norm == "EX" and symm_norm == "VG") or (polish_norm == "VG" and symm_norm == "EX"):
            return 1
        elif polish_norm == "VG" and symm_norm == "VG":
            return 2
        elif (polish_norm == "VG" and symm_norm == "GD") or (polish_norm == "GD" and symm_norm == "VG"):
            return 2
        elif polish_norm == "GD" and symm_norm == "GD":
            return 3
        elif (polish_norm == "GD" and symm_norm == "FR") or (polish_norm == "FR" and symm_norm == "GD"):
            return 3
        else:
            return 4  # Default/Unknown for fancy
    
    # Normal case: All three grades present (for ROUND diamonds)
    sort_no = SORT_NO_LOOKUP_ROUND.get((cut_norm, polish_norm, symm_norm), None)
    
    if sort_no is not None:
        return sort_no
    
    # Fallback: If exact combination not in table, estimate based on grade quality
    # This handles edge cases not in the predefined table
    grades = [cut_norm, polish_norm, symm_norm]
    
    if all(g == "EX" for g in grades):
        return 1
    elif all(g in ["EX", "VG"] for g in grades):
        return 2
    elif all(g in ["EX", "VG"] for g in grades) or all(g == "VG" for g in grades):
        return 3
    elif all(g in ["VG", "GD"] for g in grades):
        return 4
    elif all(g in ["GD", "VG"] for g in grades) or all(g == "GD" for g in grades):
        return 5
    elif any(g == "FR" for g in grades):
        return 6 if "GD" in grades else 7
    elif any(g == "PR" for g in grades):
        return 9
    else:
        return 8  # Unknown

def get_allowed_sort_nos(sort_no: int) -> List[int]:
    """
    Get allowed SORT_NO values (same or better quality only).
    
    IMPORTANT: Match only SAME or BETTER quality, not one level down.
    
    Examples:
    - Company SORT_NO 1 matches: 1 only
    - Company SORT_NO 2 matches: 1, 2
    - Company SORT_NO 3 matches: 1, 2, 3
    - Company SORT_NO 5 matches: 1, 2, 3, 4, 5
    """
    if sort_no <= 1:
        return [1]  # Best quality - match only same
    elif sort_no <= 2:
        return [1, 2]  # Match better and same
    elif sort_no <= 3:
        return [1, 2, 3]  # Match better and same
    elif sort_no <= 4:
        return [1, 2, 3, 4]
    elif sort_no <= 5:
        return [1, 2, 3, 4, 5]
    elif sort_no <= 6:
        return [1, 2, 3, 4, 5, 6]
    elif sort_no <= 7:
        return [1, 2, 3, 4, 5, 6, 7]
    elif sort_no == 9:
        return [1, 2, 3, 4, 5, 6, 7, 9]
    else:
        return [1, 2, 3, 4, 5, 6, 7, 9]

# ==========================
# FLUORESCENCE MATCHING LOGIC
# ==========================

FLUOR_MATCHING = {
    "N": ["N"],                    # NON matches only NON
    "F": ["F", "N"],              # FNT matches FNT and NON
    "M": ["M", "F", "N"],         # MED matches MED, FNT, and NON
    "VS": ["VS", "F", "N","s","M"],       # Very Slight matches VS, FNT, and NON
    "S": ["S", "M", "F", "N"]  # Strong matches all
}

def get_fluor_matches(fluor: str) -> List[str]:
    """Get fluorescence matches based on exact-or-broader logic."""
    return FLUOR_MATCHING.get(fluor, [fluor])

# ==========================
# Helpers: Parsing & Normalization
# ==========================

def parse_rapnet_filename(filename: str) -> Tuple[Optional[str], Optional[float], Optional[float]]:
    """Parse filenames like 'ROUND 0.30 TO 0.34.xlsx' or 'FANCY 1.00 TO UP.xlsx'."""
    base = filename.rsplit("/", 1)[-1]
    base = base.rsplit("\\", 1)[-1]
    base_no_ext = re.sub(r"\.(xlsx|xls)$", "", base, flags=re.IGNORECASE)
    m = re.search(r"\b(ROUND|FANCY)\b\s+([0-9]+(?:\.[0-9]+)?)\s+TO\s+([0-9]+(?:\.[0-9]+)?|UP)\b", 
                  base_no_ext, flags=re.IGNORECASE)
    if not m:
        return (None, None, None)
    shape_label = m.group(1).upper()
    min_carat = float(m.group(2))
    upper = m.group(3).upper()
    max_carat = None if upper == "UP" else float(upper)
    return (shape_label, min_carat, max_carat)

def normalize_string(val: object) -> str:
    """Normalize string values."""
    if pd.isna(val):
        return ""
    return str(val).strip().upper()

def normalize_carat(val: object) -> Optional[float]:
    """Normalize carat values."""
    try:
        num = pd.to_numeric(val, errors="coerce")
        if pd.isna(num):
            return None
        return round(float(num), 2)
    except Exception:
        return None

def normalize_cert_lab(val: object) -> str:
    """Normalize certificate/lab values to standard codes."""
    s = normalize_string(val)
    s = re.sub(r"[^A-Z0-9]", "", s)
    
    cert_map = {
        "GIA": "GIA", "IGI": "IGI", "HRD": "HRD", "GCAL": "GCAL",
        "AGS": "AGS", "EGL": "EGL", "EGLUSA": "EGLUSA", "EGLINT": "EGLINT",
    }
    
    if s in cert_map:
        return cert_map[s]
    
    if s.startswith("GIA"):
        return "GIA"
    if s.startswith("IGI"):
        return "IGI"
    if s.startswith("HRD"):
        return "HRD"
    
    return s if s else "NONE"

def normalize_cert_no(val: object) -> str:
    """Normalize certificate number or package number."""
    if pd.isna(val):
        return ""
    cert_no = str(val).strip().upper()
    # Remove any extra spaces and special characters, keep alphanumeric and hyphens
    cert_no = re.sub(r'[^A-Z0-9\-]', '', cert_no)
    return cert_no

# Shape mapping
SHAPE_MAPPING = {
    "CUSHION": "CUSHION", "EMERALD": "EMERALD", "FRECUSHION": "CUSHION",
    "HEART": "HEART", "MARQUISE": "MARQUISE", "OTHER": "OTHER",
    "OVAL": "OVAL", "PEAR": "PEAR", "PRINCESS": "PRINCESS",
    "RADIANT": "RADIANT", "ROUND": "ROUND", 
    "ROUND-CONNERED": "ROUND-CONNERED", "ROUND-CORNERED": "ROUND-CONNERED",
}

def normalize_shape(val: object) -> str:
    """Normalize shape values."""
    s = normalize_string(val)
    s = re.sub(r"[^A-Z]", "", s)
    
    if s in SHAPE_MAPPING:
        return SHAPE_MAPPING[s]
    
    for key, value in SHAPE_MAPPING.items():
        if key in s or s in key:
            return value
    
    return "OTHER"

def normalize_shape_to_round_fancy(shape: object) -> str:
    """Convert shape to ROUND or FANCY."""
    s = normalize_shape(shape)
    return "ROUND" if s == "ROUND" else "FANCY"

# Fluorescence mapping
KDL_FLUOR_MAP = {
    "FNT": "F", "FAINT": "F", "MED": "M", "MEDIUM": "M",
    "NON": "N", "NONE": "N", "STG": "S", "STRONG": "S",
    "VSL": "VS", "VERY SLIGHT": "VS", "VERYSLIGHT": "VS", "VS": "VS",
}

def map_kdl_fluor(val: object) -> str:
    """Map KDL fluorescence values."""
    s = normalize_string(val)
    s = re.sub(r"\bBLUE\b", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = s.replace(" ", "")
    
    if s in KDL_FLUOR_MAP:
        return KDL_FLUOR_MAP[s]
    if s in {"F", "M", "N", "S", "VS"}:
        return s
    if "VERY" in s and ("SLIGHT" in s or s == "VSL"):
        return "VS"
    if s.startswith("MED"):
        return "M"
    if s.startswith("STR"):
        return "S"
    if s.startswith("FAI"):
        return "F"
    if s.startswith("NON") or s == "NONE":
        return "N"
    return s

def map_rapnet_fluor(val: object) -> str:
    """Map RapNet fluorescence values."""
    s = normalize_string(val)
    s = re.sub(r"\bBLUE\b", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    k = re.sub(r"[^A-Z]", "", s)
    
    if k in {"F", "M", "N", "S", "VS"}:
        return k
    if k in {"FAINT", "FNT"}:
        return "F"
    if k in {"MEDIUM", "MED"}:
        return "M"
    if k in {"NONE", "NON"}:
        return "N"
    if k in {"STRONG", "STG"}:
        return "S"
    if k in {"VERYSLIGHT", "VSL"}:
        return "VS"
    return k

def normalize_clarity_value(val: object) -> str:
    """Normalize clarity values."""
    s = normalize_string(val)
    s = re.sub(r"[^A-Z0-9]", "", s)
    if s in {"FLAWLESS", "FL"}:
        return "FL"
    if s in {"INTERNALLYFLAWLESS", "IF"}:
        return "IF"
    allowed = {"VVS1", "VVS2", "VS1", "VS2", "SI1", "SI2", "SI3", "I1", "I2", "I3"}
    if s in allowed:
        return s
    return s

def normalize_grade_value(val: object) -> str:
    """
    Normalize cut/polish/symmetry grades.
    
    IMPORTANT: For fancy shapes, Cut is often blank (--) or N/A.
    In this case, return empty string so it's excluded from SORT_NO calculation.
    """
    s = normalize_string(val)
    
    # Handle blank/empty values - return empty string (not EX!)
    if s in ["", "--", "NONE", "N/A", "NA", "NULL"]:
        return ""
    
    s = re.sub(r"[^A-Z]", "", s)
    if s in {"EX", "EXCELLENT", "ID", "IDEAL"}:
        return "EX"
    if s in {"VG", "VERYGOOD", "VGOOD", "VGD"}:
        return "VG"
    if s in {"G", "GOOD", "GD"}:
        return "GD"
    if s in {"F", "FAIR", "FR"}:
        return "FR"
    if s in {"P", "POOR", "PR"}:
        return "PR"
    
    # If unrecognized, return empty string
    return ""

# ==========================
# Data Ingestion
# ==========================

def read_company_type1(uploaded_file) -> pd.DataFrame:
    """Read company file Type 1: header at row 3, data from row 4."""
    df = pd.read_excel(uploaded_file, header=2)
    
    # Column mapping for Type 1
    colmap = {
        "LOCATION": "Location",
        "STOCK NO": "Stock No",
        "SHAPE": "Shape",
        "CARAT(CTS)": "Carat",
        "CARAT": "Carat",
        "COLOR": "Color",
        "CLARITY(PURITY)": "Clarity",
        "CLARITY": "Clarity",
        "PURITY": "Clarity",
        "CUT": "Cut",
        "POLISH": "Polish",
        "SYMM": "Symm",
        "FLUOR(FLS)": "Fluor",
        "FLUOR": "Fluor",
        "FLS": "Fluor",
        "CERT(LAB)": "Cert",
        "CERT": "Cert",
        "LAB": "Cert",
        "CERT NO": "Cert No",
        "RAP": "Rap",
        "BACK(DISC%)": "back",
        "BACK": "back",
        "DISC%": "back",
        "$/CT(NET.RATE)": "$/CT",
        "$/CT": "$/CT",
        "NET.RATE": "$/CT",
        "DOLLAR(NET.VALUE)": "Dollar",
        "DOLLAR": "Dollar",
        "NET.VALUE": "Dollar",
    }
    
    existing_cols = {c.upper(): c for c in df.columns}
    
    rename_pairs = {}
    for key, target in colmap.items():
        if key in existing_cols:
            rename_pairs[existing_cols[key]] = target
    
    df = df.rename(columns=rename_pairs)
    return df

def read_company_type2(uploaded_file) -> pd.DataFrame:
    """Read company file Type 2: header at row 1, data from row 2."""
    df = pd.read_excel(uploaded_file, header=0)
    
    # Column mapping for Type 2
    colmap = {
        "CERT NO": "Cert No",
        "CTS": "Carat",
        "SHAPE": "Shape",
        "COLOR": "Color",
        "PURITY": "Clarity",
        "CUT": "Cut",
        "POLISH": "Polish",
        "SYMM": "Symm",
        "FLS": "Fluor",
        "LAB": "Cert",
        "RATE": "Rap",
        "DISC%": "back",
        "NET.RATE": "$/CT",
        "NET.VALUE": "Dollar",
    }
    
    existing_cols = {c.upper(): c for c in df.columns}
    
    rename_pairs = {}
    for key, target in colmap.items():
        if key in existing_cols:
            rename_pairs[existing_cols[key]] = target
    
    df = df.rename(columns=rename_pairs)
    return df

def detect_company_file_type(uploaded_file) -> int:
    """Detect company file type (1 or 2)."""
    try:
        # Try Type 1 (header at row 3)
        df1 = pd.read_excel(uploaded_file, header=2, nrows=1)
        cols1 = [str(c).upper() for c in df1.columns]
        
        # Try Type 2 (header at row 1)
        df2 = pd.read_excel(uploaded_file, header=0, nrows=1)
        cols2 = [str(c).upper() for c in df2.columns]
        
        # Type 1 has specific columns like "STOCK NO", "LOCATION"
        type1_indicators = ["STOCK NO", "LOCATION", "MEASUREMENTS"]
        type1_count = sum(1 for ind in type1_indicators if any(ind in c for c in cols1))
        
        # Type 2 starts directly with "CERT NO", "CTS"
        type2_indicators = ["CERT NO", "CTS", "PURITY"]
        type2_count = sum(1 for ind in type2_indicators if any(ind in c for c in cols2))
        
        if type1_count >= 2:
            return 1
        elif type2_count >= 2:
            return 2
        else:
            return 1  # Default to Type 1
    except:
        return 1

def read_kdl_excel(uploaded_file) -> pd.DataFrame:
    """Read company stock file (auto-detect type)."""
    file_type = detect_company_file_type(uploaded_file)
    
    if file_type == 1:
        df = read_company_type1(uploaded_file)
    else:
        df = read_company_type2(uploaded_file)
    
    # Normalize columns
    df["Shape_norm"] = df.get("Shape", "").apply(normalize_shape_to_round_fancy)
    df["Shape_detail"] = df.get("Shape", "").apply(normalize_shape)
    df["Carat_norm"] = df.get("Carat", np.nan).apply(normalize_carat)
    df["Color_norm"] = df.get("Color", "").apply(lambda x: re.sub(r"\s+", "", normalize_string(x)))
    df["Clarity_norm"] = df.get("Clarity", "").apply(normalize_clarity_value)
    df["Cut_norm"] = df.get("Cut", "").apply(normalize_grade_value)
    df["Polish_norm"] = df.get("Polish", "").apply(normalize_grade_value)
    df["Symm_norm"] = df.get("Symm", "").apply(normalize_grade_value)
    df["Fluor_norm"] = df.get("Fluor", "").apply(map_kdl_fluor)
    df["Cert_norm"] = df.get("Cert", "").apply(normalize_cert_lab)
    df["Cert_No_norm"] = df.get("Cert No", "").apply(normalize_cert_no)

    # Calculate SORT_NO
    df["SORT_NO"] = df.apply(
        lambda row: get_sort_no(row["Cut_norm"], row["Polish_norm"], row["Symm_norm"]), 
        axis=1
    )

    # Handle pricing
    df["back"] = pd.to_numeric(df.get("back", np.nan), errors="coerce")
    df["Carat"] = pd.to_numeric(df.get("Carat", np.nan), errors="coerce")

    dollar_col = "Dollar" if "Dollar" in df.columns else ("Price" if "Price" in df.columns else None)
    if dollar_col:
        df["KDL_Price"] = pd.to_numeric(df[dollar_col], errors="coerce")
    else:
        df["KDL_Price"] = np.nan
    
    if "$/CT" in df.columns:
        usd_ct = pd.to_numeric(df["$/CT"], errors="coerce")
        df["KDL_Price"] = df["KDL_Price"].fillna(usd_ct * df["Carat"])
        df["KDL_PerCarat"] = usd_ct
    else:
        df["KDL_PerCarat"] = df["KDL_Price"] / df["Carat"]

    df = df.reset_index().rename(columns={"index": "KDL_ID"})
    return df

def read_rapnet_excel(uploaded_file, shape_label_from_name: Optional[str]) -> pd.DataFrame:
    """Read RapNet file with header at row 1, skip row 2, data from row 3."""
    try:
        xls = pd.ExcelFile(uploaded_file)
    except Exception:
        ext = str(uploaded_file.name).split(".")[-1].lower()
        engine = "openpyxl" if ext == "xlsx" else "xlrd"
        xls = pd.ExcelFile(uploaded_file, engine=engine)

    frames = []
    for sheet in xls.sheet_names:
        try:
            # Header at row 1 (index 0), skip row 2 (index 1)
            df = pd.read_excel(xls, sheet_name=sheet, header=0, skiprows=[1])
        except Exception:
            try:
                df = pd.read_excel(xls, sheet_name=sheet, header=0)
            except Exception:
                df = pd.read_excel(xls, sheet_name=sheet)
        
        if df is None or df.empty:
            continue
        frames.append(df)

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)

    # Map columns - including Cert No and Packet No
    colmap_raw = {
        "CTS": "Cts",
        "SHAPE": "Shape",
        "COLOR": "Color",
        "PURITY": "Purity",
        "CUT": "Cut",
        "POLISH": "Polish",
        "SYMM": "Symm",
        "FLS": "Fls",
        "LAB": "Lab",
        "DISC%": "Disc%",
        "NET.RATE": "Net.Rate",
        "COMPANY": "Company",
        "CERT NO": "Cert No",
        "PACKET NO": "Packet No",
        "STOCK NO": "Stock No"
    }
    
    existing_cols = {c.upper(): c for c in df.columns}
    
    rename_pairs = {}
    for key, target in colmap_raw.items():
        if key in existing_cols:
            rename_pairs[existing_cols[key]] = target
    
    df = df.rename(columns=rename_pairs)

    # Add missing columns
    for col in colmap_raw.values():
        if col not in df.columns:
            df[col] = np.nan

    # Normalize columns
    if shape_label_from_name in {"ROUND", "FANCY"}:
        df["Shape_norm"] = shape_label_from_name
    else:
        df["Shape_norm"] = df["Shape"].apply(lambda x: "ROUND" if normalize_string(x) == "ROUND" else "FANCY")
    
    df["Shape_detail"] = df["Shape"].apply(normalize_shape)
    df["Carat_norm"] = df["Cts"].apply(normalize_carat)
    df["Color_norm"] = df["Color"].apply(lambda x: re.sub(r"\s+", "", normalize_string(x)))
    df["Clarity_norm"] = df["Purity"].apply(normalize_clarity_value)
    df["Cut_norm"] = df["Cut"].apply(normalize_grade_value)
    df["Polish_norm"] = df["Polish"].apply(normalize_grade_value)
    df["Symm_norm"] = df["Symm"].apply(normalize_grade_value)
    df["Fluor_norm"] = df["Fls"].apply(map_rapnet_fluor)
    df["Cert_norm"] = df["Lab"].apply(normalize_cert_lab)
    
    # Handle certificate number and packet number
    df["Cert_No_norm"] = df["Cert No"].apply(normalize_cert_no)
    df["Packet_No_norm"] = df["Packet No"].apply(normalize_cert_no)
    df["Stock_No_norm"] = df["Stock No"].apply(normalize_cert_no)
    
    # Create a unique identifier for diamonds
    # Priority: Cert No > Packet No > Stock No
    df["Diamond_ID"] = df.apply(
        lambda row: (
            row["Cert_No_norm"] if row["Cert_No_norm"] != "" 
            else row["Packet_No_norm"] if row["Packet_No_norm"] != ""
            else row["Stock_No_norm"] if row["Stock_No_norm"] != ""
            else f"UNIQUE_{row.name}"
        ), 
        axis=1
    )

    # Calculate SORT_NO for RapNet diamonds
    df["SORT_NO"] = df.apply(
        lambda row: get_sort_no(row["Cut_norm"], row["Polish_norm"], row["Symm_norm"]), 
        axis=1
    )

    df["Disc%"] = pd.to_numeric(df["Disc%"], errors="coerce")
    df["Net.Rate"] = pd.to_numeric(df["Net.Rate"], errors="coerce")
    df["Company"] = df["Company"].astype(str).fillna("")

    # Filter valid rows
    core_mask = (
        df["Carat_norm"].notna()
        & df["Color_norm"].ne("")
        & df["Clarity_norm"].ne("")
        & df["Fluor_norm"].ne("")
        & df["Cert_norm"].ne("")
    )
    df = df.loc[core_mask].reset_index(drop=True)

    return df

# ==========================
# MATCHING LOGIC WITH DUPLICATE REMOVAL
# ==========================

def remove_duplicate_diamonds(matched_diamonds: pd.DataFrame) -> pd.DataFrame:
    """
    Remove duplicate diamonds that have the same certificate/packet number AND same configuration.
    
    IMPORTANT: Only remove duplicates if they have:
    - Same Diamond_ID (Cert No/Packet No/Stock No) AND
    - Same configuration (Shape, Carat, Color, Clarity, Cut, Polish, Symm)
    
    If diamonds have same Packet No but different configurations, keep both.
    If diamonds have DIFFERENT Cert No, ALWAYS keep both (even if config looks similar).
    
    The function keeps the diamond with the best (most negative) discount for each unique
    ID + configuration combination.
    
    Example:
        Packet "ABC123" with 3 diamonds:
        - Diamond A: 0.50ct D VVS1, Disc% = -5.0
        - Diamond B: 0.50ct D VVS1, Disc% = -3.0  <- Remove (same config as A)
        - Diamond C: 0.51ct E VS1, Disc% = -4.0  <- Keep (different config)
        
        Result: Keep Diamond A and Diamond C
    """
    if matched_diamonds.empty:
        return matched_diamonds
    
    # Create a configuration key combining Diamond_ID with critical attributes
    # Round carat to 2 decimals to handle floating point comparison
    matched_diamonds = matched_diamonds.copy()
    
    # IMPORTANT: Diamond_ID includes Cert/Packet/Stock identifier
    # If Diamond_IDs are different (different certs), they're ALWAYS different diamonds
    # Only group by config if they have the SAME Diamond_ID
    
    matched_diamonds["Config_Key"] = (
        matched_diamonds["Diamond_ID"].astype(str) + "_" +
        matched_diamonds["Shape_detail"].astype(str) + "_" +
        matched_diamonds["Carat_norm"].round(3).astype(str) + "_" +  # Changed to 3 decimals for precision
        matched_diamonds["Color_norm"].astype(str) + "_" +
        matched_diamonds["Clarity_norm"].astype(str) + "_" +
        matched_diamonds["Cut_norm"].astype(str) + "_" +
        matched_diamonds["Polish_norm"].astype(str) + "_" +
        matched_diamonds["Symm_norm"].astype(str)
    )
    
    # Count unique config keys for debugging
    unique_configs = matched_diamonds["Config_Key"].nunique()
    total_diamonds = len(matched_diamonds)
    
    # For each unique configuration, keep the one with the LOWEST (most negative) Disc%
    # Use idxmin to get the index of the minimum discount for each group
    best_indices = matched_diamonds.groupby("Config_Key")["Disc%"].idxmin()
    
    # Select only those rows
    best_matches = matched_diamonds.loc[best_indices].copy()
    
    # Remove the temporary Config_Key column
    best_matches = best_matches.drop(columns=["Config_Key"])
    
    # Debug: If we removed more than half the diamonds, something might be wrong
    if len(best_matches) < total_diamonds * 0.5 and total_diamonds > 2:
        # This suggests aggressive duplicate removal
        # But this is expected if there are true duplicates
        pass
    
    return best_matches.reset_index(drop=True)

def perform_priority_matching(kdl_row: pd.Series, rapnet_df: pd.DataFrame) -> pd.DataFrame:
    """
    PRIORITY MATCHING LOGIC:
    1. Detect shape (ROUND or FANCY)
    2. Match carat based on shape-specific carat range table
    3. Exact Color matching
    4. Exact Clarity matching
    5. SORT_NO group matching (same or better quality)
    6. Fluorescence exact-or-broader matching
    7. Certificate Lab exact matching
    8. Remove duplicates with same cert/packet number and configuration
    9. Sort by discount with stable secondary sort by index
    """
    shape = kdl_row["Shape_norm"]
    carat = kdl_row["Carat_norm"]
    color = kdl_row["Color_norm"]
    clarity = kdl_row["Clarity_norm"]
    fluor = kdl_row["Fluor_norm"]
    cert = kdl_row["Cert_norm"]
    sort_no = kdl_row["SORT_NO"]
    
    # Get carat range for matching based on shape
    min_carat, max_carat = get_carat_range(carat, shape)
    
    # Base filter for shape
    base_filter = (rapnet_df["Shape_norm"] == shape)
    
    # For fancy shapes, match detailed shape
    if shape == "FANCY" and "Shape_detail" in kdl_row and "Shape_detail" in rapnet_df.columns:
        shape_detail = kdl_row["Shape_detail"]
        base_filter = base_filter & (rapnet_df["Shape_detail"] == shape_detail)
    
    # Get allowed SORT_NO values (same or better quality)
    allowed_sort_nos = get_allowed_sort_nos(sort_no)
    
    # Apply all filters
    matched_diamonds = rapnet_df.loc[
        base_filter
        & (rapnet_df["Carat_norm"] >= min_carat)      # Carat range matching (shape-specific)
        & (rapnet_df["Carat_norm"] <= max_carat)
        & (rapnet_df["Color_norm"] == color)          # Exact color matching
        & (rapnet_df["Clarity_norm"] == clarity)      # Exact clarity matching
        & (rapnet_df["Fluor_norm"].isin(get_fluor_matches(fluor)))  # Fluorescence matching
        & (rapnet_df["Cert_norm"] == cert)            # Exact certificate matching
        & (rapnet_df["SORT_NO"].isin(allowed_sort_nos))  # SORT_NO group matching
    ].copy()
    
    # If we have matches, remove duplicates and sort by discount
    if not matched_diamonds.empty:
        # Remove duplicate diamonds with same certificate/packet number AND configuration
        matched_diamonds = remove_duplicate_diamonds(matched_diamonds)
        
        # Sort by discount (more negative first), with stable sort using original index as tiebreaker
        # This ensures consistent ordering when discounts are identical
        matched_diamonds = matched_diamonds.sort_values(
            by=["Disc%", "Carat_norm", "Net.Rate"], 
            ascending=[True, True, True]
        ).reset_index(drop=True)
        
        matched_diamonds["Match_Type"] = "Priority"
        return matched_diamonds
    
    # If no matches found, return empty
    return pd.DataFrame()

# ==========================
# Helper Functions
# ==========================

def get_empty_match_dict() -> dict:
    """Get dictionary with empty match columns."""
    result = {}
    for i in range(1, 6):
        result[f"Pos{i}_Price"] = np.nan
        result[f"Pos{i}_Company"] = ""
        result[f"Pos{i}_Disc"] = np.nan
    result["Top5_Avg_Disc"] = np.nan
    result["My_RapNet_Position"] = np.nan
    result["NO_BGM"] = 0
    return result

def attach_empty_match_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Attach empty match columns to dataframe."""
    out = df.copy()
    empty_dict = get_empty_match_dict()
    for key, value in empty_dict.items():
        out[key] = value
    return out

def select_relevant_files(kdl_df: pd.DataFrame, rapnet_files: List) -> List:
    """Select relevant RapNet files based on company data."""
    carats_by_shape = {
        "ROUND": set(kdl_df.loc[kdl_df["Shape_norm"] == "ROUND", "Carat_norm"].dropna().unique().tolist()),
        "FANCY": set(kdl_df.loc[kdl_df["Shape_norm"] == "FANCY", "Carat_norm"].dropna().unique().tolist()),
    }

    selected = []
    for f in rapnet_files:
        shape_label, cmin, cmax = parse_rapnet_filename(getattr(f, "name", str(f)))
        
        # If filename doesn't match pattern, include it
        if shape_label not in {"ROUND", "FANCY"}:
            selected.append((f, shape_label, cmin, cmax))
            continue
        
        candidate_carats = carats_by_shape.get(shape_label, set())
        if not candidate_carats:
            continue
        
        # Check if any company diamond carat falls in this file's range
        if cmin is None and cmax is None:
            selected.append((f, shape_label, cmin, cmax))
            continue
        
        if cmax is None:  # "UP" case
            overlap = any(c >= cmin for c in candidate_carats)
        else:
            overlap = any((c >= cmin and c <= cmax) for c in candidate_carats)
        
        if overlap:
            selected.append((f, shape_label, cmin, cmax))
    
    return selected

def compute_matches_for_chunk(kdl_chunk: pd.DataFrame, rapnet_df: pd.DataFrame) -> pd.DataFrame:
    """Compute matches for a chunk of company diamonds."""
    if rapnet_df is None or rapnet_df.empty or kdl_chunk.empty:
        return attach_empty_match_columns(kdl_chunk)

    results = []
    
    for idx, kdl_row in kdl_chunk.iterrows():
        # Perform priority matching
        all_matches = perform_priority_matching(kdl_row, rapnet_df)
        
        if len(all_matches) == 0:
            result_row = kdl_row.to_dict()
            result_row.update(get_empty_match_dict())
            results.append(result_row)
            continue
        
        # Calculate position price
        all_matches["Position_Price"] = all_matches["Net.Rate"] * kdl_row["Carat"]
        
        # Get top 5
        top5 = all_matches.head(5).copy()
        
        # Calculate metrics
        result_row = kdl_row.to_dict()
        
        # Top 5 positions
        for i, (_, match) in enumerate(top5.iterrows(), 1):
            result_row[f"Pos{i}_Price"] = match["Position_Price"]
            result_row[f"Pos{i}_Company"] = match["Company"]
            result_row[f"Pos{i}_Disc"] = match["Disc%"]
        
        # Fill remaining positions
        for i in range(len(top5) + 1, 6):
            result_row[f"Pos{i}_Price"] = np.nan
            result_row[f"Pos{i}_Company"] = ""
            result_row[f"Pos{i}_Disc"] = np.nan
        
        # Averages
        result_row["Top5_Avg_Disc"] = top5["Disc%"].mean() if len(top5) > 0 else np.nan
        
        # My position in RapNet
        kdl_back = kdl_row.get("back", np.nan)
        if pd.notna(kdl_back):
            better_count = (all_matches["Disc%"] < kdl_back).sum()
            result_row["My_RapNet_Position"] = int(better_count) + 1
        else:
            result_row["My_RapNet_Position"] = np.nan
        
        result_row["NO_BGM"] = len(all_matches)
        results.append(result_row)
    
    return pd.DataFrame(results)

# ==========================
# Main Function
# ==========================

def main():
    st.set_page_config(page_title="Diamond Matching Algorithm", layout="wide")
    st.title("💎 Diamond Matching Algorithm - Company vs RapNet")

    st.markdown(
        """
        ### Matching Rules:
        
        1. **Shape Detection**: ROUND → Search in Round files, Other → Search in Fancy files
        2. **Carat Range Matching**: Use predefined carat range table
        3. **Exact Color Matching**: Must match exactly (e.g., D = D)
        4. **Exact Clarity Matching**: Must match exactly (e.g., VVS1 = VVS1)
        5. **SORT_NO Group Matching**: Match same or better quality groups (not exact grades)
        6. **Fluorescence Matching**: Exact-or-broader logic (NON→NON, FNT→FNT+NON, MED→MED+FNT+NON)
        7. **Certificate Lab Matching**: Exact match only (GIA = GIA)
        8. **Duplicate Removal**: Only one diamond per certificate/packet number (best discount kept)
        
        **Sorting**: Diamonds sorted by discount% (more negative = better position)
        """
    )

    col1, col2 = st.columns(2)
    with col1:
        kdl_file = st.file_uploader(
            "📂 Upload Company Stock Excel",
            type=["xlsx", "xls"],
            accept_multiple_files=False,
            help="Supports both Type 1 (header row 3) and Type 2 (header row 1) formats.",
        )
    with col2:
        rapnet_files = st.file_uploader(
            "📂 Upload RapNet Excel Files (Multiple)",
            type=["xlsx", "xls"],
            accept_multiple_files=True,
            help="Headers at row 1; skip row 2.",
        )

    process_clicked = st.button("🔍 Start Matching", type="primary")

    if not process_clicked:
        st.stop()

    if kdl_file is None:
        st.error("❌ Please upload the Company Stock Excel file.")
        st.stop()

    if not rapnet_files:
        st.error("❌ Please upload at least one RapNet Excel file.")
        st.stop()

    start_time = time.time()

    with st.spinner("📖 Reading Company file..."):
        kdl_df = read_kdl_excel(kdl_file)
        st.success(f"✅ Loaded {len(kdl_df)} company diamonds")

    # Select relevant RapNet files
    relevant = select_relevant_files(kdl_df, rapnet_files)
    if not relevant:
        st.warning("⚠️ No relevant RapNet files detected. Using all uploaded files.")
        relevant = [(f, None, None, None) for f in rapnet_files]

    # Read RapNet files
    rapnet_frames = []
    progress_text = st.empty()
    for idx, (f, shape_lab, cmin, cmax) in enumerate(relevant, start=1):
        progress_text.markdown(f"📄 Reading RapNet file {idx}/{len(relevant)}: `{getattr(f, 'name', 'file')}`")
        df_rn = read_rapnet_excel(f, shape_lab)
        if df_rn is not None and not df_rn.empty:
            rapnet_frames.append(df_rn)
    progress_text.empty()

    if not rapnet_frames:
        st.error("❌ No usable data found in RapNet files.")
        st.stop()

    rapnet_df = pd.concat(rapnet_frames, ignore_index=True)
    st.success(f"✅ Loaded {len(rapnet_df)} RapNet diamonds")

    # Filter RapNet data to only relevant carats
    kdl_carats = set(kdl_df["Carat_norm"].dropna().unique().tolist())
    rapnet_df = rapnet_df.loc[rapnet_df["Carat_norm"].isin(kdl_carats)].reset_index(drop=True)

    # Process in chunks
    total = len(kdl_df)
    chunk_size = 50
    num_chunks = (total + chunk_size - 1) // chunk_size
    bar = st.progress(0)
    status = st.empty()

    results = []
    for i in range(num_chunks):
        start = i * chunk_size
        end = min((i + 1) * chunk_size, total)
        status.markdown(f"⚙️ Processing diamonds {start + 1}–{end} of {total}...")
        bar.progress(int((end / total) * 100))

        kdl_chunk = kdl_df.iloc[start:end].copy()
        chunk_result = compute_matches_for_chunk(kdl_chunk, rapnet_df)
        results.append(chunk_result)

    final_results = pd.concat(results, ignore_index=True)

    # Prepare output
    final_results.insert(0, "SR NO", range(1, len(final_results) + 1))

    elapsed = time.time() - start_time
    st.success(f"✅ Matching complete in {elapsed:.2f} seconds! Processed {total} diamonds.")

    # Display results
    st.subheader("📋 Results Preview (First 50 rows)")
    st.dataframe(final_results.head(50), use_container_width=True)

    # Download button
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        final_results.to_excel(writer, index=False, sheet_name="Matching_Results")
    buffer.seek(0)

    st.download_button(
        label="📥 Download Complete Results (Excel)",
        data=buffer,
        file_name="diamond_matching_results.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    # Display summary statistics
    st.subheader("📊 Summary Statistics")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        matched_count = (final_results["NO_BGM"] > 0).sum()
        st.metric("Diamonds Matched", matched_count)
    
    with col2:
        no_match_count = (final_results["NO_BGM"] == 0).sum()
        st.metric("No Matches Found", no_match_count)
    
    with col3:
        avg_matches = final_results["NO_BGM"].mean()
        st.metric("Avg Matches per Diamond", f"{avg_matches:.1f}")
    
    with col4:
        avg_disc = final_results["Top5_Avg_Disc"].mean()
        st.metric("Avg Top5 Discount", f"{avg_disc:.2f}%")

if __name__ == "__main__":
    main()
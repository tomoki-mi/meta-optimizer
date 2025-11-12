import pandas as pd
import io
from typing import Optional

def dataframe_to_excel_bytes(df: pd.DataFrame) -> bytes:
    """
    Converts a pandas DataFrame to an in-memory Excel file (bytes).

    Args:
        df: The DataFrame to convert.

    Returns:
        The content of the Excel file as bytes.
    """
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='OptimizationHistory')
    processed_data = output.getvalue()
    return processed_data

def excel_bytes_to_dataframe(file_bytes: bytes) -> Optional[pd.DataFrame]:
    """
    Reads an Excel file from bytes into a pandas DataFrame.

    Args:
        file_bytes: The byte content of the uploaded Excel file.

    Returns:
        A pandas DataFrame, or None if the file cannot be parsed.
    """
    if not file_bytes:
        return None
    try:
        df = pd.read_excel(io.BytesIO(file_bytes))
        return df
    except Exception as e:
        print(f"Error reading Excel file: {e}")
        return None

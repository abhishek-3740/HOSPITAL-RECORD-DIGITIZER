import pandas as pd
from openpyxl.styles import PatternFill, Font, Alignment
from openpyxl.utils import get_column_letter

def write_excel(records: list[dict], output_path: str):
    """Converts the LLM dictionary output into a formatted Excel sheet."""
    if not records:
        print("⚠️ No records to write to Excel.")
        df = pd.DataFrame()
    else:
        df = pd.DataFrame(records)

    # Save to Excel
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Patient Records")
        ws = writer.sheets["Patient Records"]

        # Format the Header Row
        header_fill = PatternFill("solid", fgColor="1F4E79")
        header_font = Font(color="FFFFFF", bold=True, size=11)
        center_align = Alignment(horizontal="center", vertical="center", wrap_text=True)

        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = center_align

        # Auto-adjust column widths
        for col_idx in range(1, ws.max_column + 1):
            ws.column_dimensions[get_column_letter(col_idx)].width = 18
            
        # Freeze the top header row
        ws.freeze_panes = "A2"
        
    print(f"💾 Saved Excel file to: {output_path}")
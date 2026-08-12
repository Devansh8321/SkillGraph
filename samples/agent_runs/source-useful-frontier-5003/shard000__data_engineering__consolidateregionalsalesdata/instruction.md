You are a data engineer at a retail company. Regional offices have submitted their quarterly sales data as CSV files in `/app/data/`. Unfortunately, the data quality varies significantly across regions.

Your task is to write a Python script at `/app/consolidate.py` that:

1. **Reads all CSV files** from `/app/data/` directory.
2. **Handles data quality issues gracefully** — some files may have:
   - Missing or malformed headers
   - Rows with non-numeric values in numeric columns (e.g., `sale_amount`)
   - Duplicate rows (exact duplicates should be removed)
   - Empty files (should be skipped without crashing)
   - Extra whitespace in column names or string values
3. **Standardizes the schema** to these columns (in this order):
   - `region` (string) — extracted from the filename pattern `sales_<REGION>.csv` (uppercase the region name)
   - `date` (string in YYYY-MM-DD format)
   - `product` (string, stripped of leading/trailing whitespace)
   - `quantity` (integer)
   - `sale_amount` (float, rounded to 2 decimal places)
4. **Filters out invalid rows** where:
   - `date` cannot be parsed as a valid date
   - `quantity` is not a positive integer
   - `sale_amount` is not a positive number
5. **Sorts** the final output by `region` (ascending), then `date` (ascending), then `product` (ascending).
6. **Writes two output files**:
   - `/app/output/consolidated.parquet` — the clean, consolidated data as a Parquet file
   - `/app/output/report.json` — a JSON report with the following structure:
     ```json
     {
       "total_records": <int>,
       "records_per_region": {"REGION1": <int>, "REGION2": <int>, ...},
       "total_revenue": <float, rounded to 2 decimals>,
       "revenue_per_region": {"REGION1": <float>, "REGION2": <float>, ...},
       "files_processed": <int>,
       "files_skipped": <int>
     }
     ```

The script should be runnable as `python /app/consolidate.py` with no arguments.

Make sure to create the `/app/output/` directory if it doesn't exist.

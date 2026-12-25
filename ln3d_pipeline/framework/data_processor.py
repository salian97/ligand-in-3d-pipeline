"""
Data processing for protein-ligand pair CSV files.
Handles reading, validating, and filtering CSV data.
"""

import pandas as pd
import os
from typing import Any, Callable, List, Optional


class DataProcessor:
    """
    Processes protein-ligand pair CSV files.
    Validates data and provides convenient access to sequences and ligand data.
    """
    
    def __init__(self, csv_path: str, required_columns: List[str]):
        """
        Initialize data processor.
        
        Args:
            csv_path: Path to CSV file with protein-ligand pairs
            required_columns: List of required column names
            
        Raises:
            FileNotFoundError: If CSV file doesn't exist
            ValueError: If required columns are missing
        """
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV file not found: {csv_path}")
        
        self.csv_path = csv_path
        
        # Read as text with no NA-sniffing, matching how ln3d_pipeline.parsers
        # wrote this file. Letting pandas infer types here would undo that work
        # one step later: an empty cell would come back as the float NaN, whose
        # str() is the four-character string "nan" -- which reads as a real
        # value to anything that does `str(cell).strip()`. A target identifier
        # of "NA" would likewise become a missing value.
        read_options = dict(dtype=str, keep_default_na=False)
        try:
            self.df = pd.read_csv(csv_path, **read_options)
        except (pd.errors.ParserError, pd.errors.DtypeWarning) as e:
            # Try with additional error handling parameters
            try:
                self.df = pd.read_csv(
                    csv_path,
                    on_bad_lines='skip',  # Skip problematic rows
                    engine='python',  # Use Python engine which is more lenient
                    **read_options
                )
            except Exception as e2:
                raise ValueError(
                    f"Failed to parse CSV file '{csv_path}':\n"
                    f"  Error 1: {e}\n"
                    f"  Error 2: {e2}\n"
                    f"  Check CSV format and ensure all quotes are properly closed."
                )
        
        self.required_columns = required_columns

        # Validate required columns
        missing = set(required_columns) - set(self.df.columns)
        if missing:
            raise ValueError(
                f"Missing required columns in CSV: {missing}\n"
                f"Available columns: {list(self.df.columns)}"
            )

        # Populated by drop_where(); one entry per row dropped by any call,
        # so callers can write a full audit trail (e.g. a filtered_out.csv)
        # instead of just losing rejected rows silently.
        self.dropped_log: List[dict] = []

    def filter_rows(self, column_filters: dict) -> 'DataProcessor':
        """
        Filter dataframe by column values.
        
        Args:
            column_filters: Dict mapping column names to values/lists of values
            
        Returns:
            Self for method chaining
        """
        for column, values in column_filters.items():
            if column not in self.df.columns:
                raise ValueError(f"Column '{column}' not found in CSV")
            
            if isinstance(values, list):
                self.df = self.df[self.df[column].isin(values)]
            else:
                self.df = self.df[self.df[column] == values]
        
        return self
    
    def remove_invalid_rows(self, columns: Optional[List[str]] = None) -> 'DataProcessor':
        """
        Remove rows with NaN or empty strings in specified columns, recording
        each one in dropped_log.

        Dropping was previously silent, so a database whose rows carry a
        ligand representation this build cannot use -- a CCD code or a
        sequence rather than a SMILES -- lost those rows between the input
        file and the YAMLs with nothing to say where they went. The rows are
        still dropped; they are now accounted for, and reaching
        filtered_out.csv is what makes "12 rows in, 4 YAMLs out" explicable.

        Args:
            columns: Columns to check (default: all required columns)

        Returns:
            Self for method chaining
        """
        columns = columns or self.required_columns

        for column in columns:
            # Absent and blank are different things and both must go: a cell
            # holding spaces is not missing, but it is just as unusable as a
            # missing one -- it becomes part of a case filename, or reaches
            # the YAML generator and stops Stage A without naming the row.
            #
            # This used to be guarded by `dtype == 'object'`, which was true
            # for a column of text under pandas 1 and 2 and is false under
            # pandas 3, where the same column arrives as StringDtype. The
            # guard silently switched the blank test off, leaving only the
            # missing-value test. Nothing here asks what the dtype is any
            # more; astype("string") gives the same answer for every version.
            blank = self.df[column].isna()
            as_text = self.df[column].astype("string").fillna("").str.strip()
            blank = blank | as_text.eq("")
            for _, row in self.df[blank].iterrows():
                self.dropped_log.append({
                    "row": row.to_dict(),
                    "column": column,
                    "reason": f"required column '{column}' is empty",
                })
            self.df = self.df[~blank]

        self.df = self.df.reset_index(drop=True)
        return self

    def drop_where(
        self,
        column: str,
        predicate: Callable[[Any], bool],
        reason: str,
    ) -> 'DataProcessor':
        """
        Drop rows where predicate(row[column]) is True, logging each dropped
        row (as a full dict of its original column values, plus the
        triggering column and reason) to self.dropped_log.

        Unlike filter_rows (exact/isin match) and remove_invalid_rows
        (NaN/blank check), this supports arbitrary per-value predicates —
        e.g. a regex check, a length cap, or an RDKit parseability check —
        with every rejection attributed to a specific, human-readable reason
        so callers can write a full audit trail instead of silently losing
        rejected rows.

        Args:
            column: Column to evaluate the predicate against
            predicate: Callable taking a single cell value, returning True
                to drop that row
            reason: Short, human-readable reason recorded for every row
                dropped by this call (e.g. "protein sequence contains '.'")

        Returns:
            Self for method chaining
        """
        if column not in self.df.columns:
            raise ValueError(f"Column '{column}' not found in CSV")

        mask = self.df[column].apply(predicate)
        for _, row in self.df[mask].iterrows():
            self.dropped_log.append({
                'row': row.to_dict(),
                'column': column,
                'reason': reason,
            })

        self.df = self.df[~mask].reset_index(drop=True)
        return self

    def get_data(self) -> pd.DataFrame:
        """Get the processed dataframe."""
        return self.df.copy()
    
    def get_grouped_data(self, group_column):
        """
        Get data grouped by one column, or by several.

        Args:
            group_column: a column name, or a list of them. With a list the
                yielded key is a tuple, in the same order.

        Yields:
            (group_key, group_dataframe) tuples
        """
        for group_key, group_df in self.df.groupby(group_column):
            yield group_key, group_df.reset_index(drop=True)
    
    def __len__(self) -> int:
        """Get number of rows in processed data."""
        return len(self.df)
    
    def __repr__(self) -> str:
        return f"DataProcessor({len(self.df)} rows, columns: {list(self.df.columns)})"

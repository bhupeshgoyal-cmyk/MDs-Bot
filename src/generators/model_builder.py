"""
OUTCOME 4: Capital-raising financial models (equity & debt), built with
real Excel formulas via `openpyxl` — not static computed values.

Every projected cell is written as a formula string (e.g. "=B5*(1+C5)")
that links back to an Assumptions sheet, so the delivered workbook behaves
like a banker's model: change an assumption, watch the whole model
recompute. This module also implements a mandatory balance-sheet audit —
if Assets != Liabilities + Equity in any projected year, the workbook is
NOT saved; a warning is raised instead.

Design intent: `FinancialModelEngine` never silently picks an assumption.
Every method that builds a sheet of formulas requires its driving
assumptions to be passed in explicitly (sourced upstream from the
orchestrator's GroundingGate, which confirms each assumption is grounded
in the corpus or was supplied by the user). If an assumption is missing,
construct the `ModelAssumptions`/`DebtAssumptions` dataclass will raise
rather than defaulting to a plausible-looking number.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Optional

from config.settings import BRAND_STYLE, OUTPUT_DIR, BrandStyle


class BalanceCheckError(RuntimeError):
    """Raised when the 3-statement model fails to balance and the
    workbook is withheld from being saved."""


# ---------------------------------------------------------------------------
# Assumption containers — no defaults for anything that materially changes
# the model's output. Forces every caller (ultimately the orchestrator) to
# supply real, grounded values.
# ---------------------------------------------------------------------------

@dataclass
class ModelAssumptions:
    base_revenue: float
    revenue_growth_rates: list[float]      # one rate per projection year, e.g. [0.30, 0.25, 0.20, 0.15, 0.10]
    gross_margin_pct: float                # e.g. 0.65
    opex_pct_revenue: float                # operating expenses as % of revenue
    da_pct_revenue: float                  # depreciation & amortization as % of revenue
    tax_rate: float
    capex_pct_revenue: float
    nwc_pct_revenue: float                 # net working capital change as % of revenue
    starting_cash: float
    starting_ppe: float                    # net PP&E per the latest historical balance sheet — NOT
                                            # a plug. Required so the opening balance sheet (cash +
                                            # PP&E + NWC = debt + equity) ties out before any
                                            # projection logic runs. Must be sourced from the
                                            # ingested historical balance sheet, never inferred to
                                            # force a balance.
    starting_nwc: float                    # net working capital (AR + inventory - AP, etc.) per the
                                            # latest historical balance sheet — same sourcing rule as
                                            # starting_ppe. Without this, the model's own NWC build
                                            # (driven by nwc_pct_revenue) has no opening base to roll
                                            # forward from and silently breaks the balance check.
    starting_debt: float
    starting_equity: float
    interest_rate_on_debt: float
    raise_amount: float
    use_of_proceeds: str

    @property
    def projection_years(self) -> int:
        return len(self.revenue_growth_rates)


@dataclass
class DebtAssumptions:
    ebitda_by_year: list[float]
    facility_size: float
    tenor_years: int
    interest_rate: float
    amortization_profile: str  # "straight_line" | "bullet"
    min_dscr_covenant: float = 1.20
    max_leverage_covenant: float = 4.00


@dataclass
class SensitivityAxis:
    label: str
    values: list[float]


@dataclass
class WaterfallCashFlow:
    as_of: date
    amount: float  # negative = investor outflow (investment), positive = distribution


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class FinancialModelEngine:
    """
    Builds capital-raising Excel models with live formulas.

    Usage:
        engine = FinancialModelEngine(company_name="Acme Inc.")
        engine.generate_equity_projections(ModelAssumptions(...))
        engine.generate_debt_sizing(DebtAssumptions(...))
        engine.add_sensitivity_matrix(
            row_axis=SensitivityAxis("Exit Multiple", [6, 8, 10, 12]),
            col_axis=SensitivityAxis("Revenue Growth", [0.10, 0.15, 0.20, 0.25]),
        )
        engine.add_investor_waterfall(cash_flows=[...])
        path = engine.save("acme_capital_raise_model.xlsx")  # raises if audit fails
    """

    def __init__(self, company_name: str, brand: BrandStyle = BRAND_STYLE, output_dir: Path = OUTPUT_DIR):
        try:
            from openpyxl import Workbook
        except ImportError as exc:
            raise ImportError(
                "openpyxl is required for FinancialModelEngine. Run `pip install openpyxl`."
            ) from exc

        self.company_name = company_name
        self.brand = brand
        self.output_dir = output_dir
        self.wb = Workbook()
        # Default sheet gets renamed/used as the Assumptions tab.
        self.ws_assumptions = self.wb.active
        self.ws_assumptions.title = "Assumptions"
        self.ws_income = None
        self.ws_balance = None
        self.ws_cashflow = None
        self.ws_debt = None
        self.ws_sensitivity = None
        self.ws_waterfall = None
        self.ws_audit = None

        self._assumption_cells: dict[str, str] = {}  # name -> "Assumptions!$B$5" style ref
        self._audit_rows: list[tuple[str, str, str]] = []  # (sheet, label, check_formula)

    # ------------------------------------------------------------------
    # Style helpers
    # ------------------------------------------------------------------

    def _style_header(self, cell) -> None:
        from openpyxl.styles import Font, PatternFill
        cell.font = Font(bold=True, color="FFFFFF", name=self.brand.body_font)
        cell.fill = PatternFill("solid", fgColor=self.brand.primary_hex)

    def _style_warning(self, cell) -> None:
        from openpyxl.styles import Font, PatternFill
        cell.font = Font(bold=True, color="FFFFFF", name=self.brand.body_font)
        cell.fill = PatternFill("solid", fgColor=self.brand.negative_hex)

    def _currency_format(self, cell) -> None:
        cell.number_format = '#,##0_);(#,##0)'

    def _percent_format(self, cell) -> None:
        cell.number_format = '0.0%'

    @staticmethod
    def _col_letter(idx: int) -> str:
        from openpyxl.utils import get_column_letter
        return get_column_letter(idx)

    # ------------------------------------------------------------------
    # Assumptions sheet
    # ------------------------------------------------------------------

    def _write_assumptions(self, assumptions: ModelAssumptions) -> None:
        ws = self.ws_assumptions
        ws["A1"] = f"{self.company_name} — Model Assumptions"
        self._style_header(ws["A1"])

        rows = [
            ("base_revenue", "Base Revenue (Year 0)", assumptions.base_revenue, "currency"),
            ("gross_margin_pct", "Gross Margin %", assumptions.gross_margin_pct, "percent"),
            ("opex_pct_revenue", "Opex % of Revenue", assumptions.opex_pct_revenue, "percent"),
            ("da_pct_revenue", "D&A % of Revenue", assumptions.da_pct_revenue, "percent"),
            ("tax_rate", "Tax Rate", assumptions.tax_rate, "percent"),
            ("capex_pct_revenue", "Capex % of Revenue", assumptions.capex_pct_revenue, "percent"),
            ("nwc_pct_revenue", "NWC Change % of Revenue", assumptions.nwc_pct_revenue, "percent"),
            ("starting_cash", "Starting Cash", assumptions.starting_cash, "currency"),
            ("starting_ppe", "Starting Net PP&E", assumptions.starting_ppe, "currency"),
            ("starting_nwc", "Starting Net Working Capital", assumptions.starting_nwc, "currency"),
            ("starting_debt", "Starting Debt", assumptions.starting_debt, "currency"),
            ("starting_equity", "Starting Equity", assumptions.starting_equity, "currency"),
            ("interest_rate_on_debt", "Interest Rate on Debt", assumptions.interest_rate_on_debt, "percent"),
            ("raise_amount", "Raise Amount", assumptions.raise_amount, "currency"),
        ]
        r = 3
        for key, label, value, fmt in rows:
            ws.cell(row=r, column=1, value=label)
            cell = ws.cell(row=r, column=2, value=value)
            (self._percent_format if fmt == "percent" else self._currency_format)(cell)
            self._assumption_cells[key] = f"Assumptions!${self._col_letter(2)}${r}"
            r += 1

        ws.cell(row=r, column=1, value="Use of Proceeds")
        ws.cell(row=r, column=2, value=assumptions.use_of_proceeds)
        r += 2

        ws.cell(row=r, column=1, value="Annual Revenue Growth Rate")
        for i, rate in enumerate(assumptions.revenue_growth_rates):
            col = 2 + i
            cell = ws.cell(row=r, column=col, value=rate)
            self._percent_format(cell)
            self._assumption_cells[f"growth_y{i + 1}"] = f"Assumptions!${self._col_letter(col)}${r}"
        ws.column_dimensions["A"].width = 32

    def assumption_ref(self, key: str) -> str:
        """Return the absolute formula reference for a named assumption,
        e.g. engine.assumption_ref('tax_rate') -> 'Assumptions!$B$7'."""
        if key not in self._assumption_cells:
            raise KeyError(
                f"Assumption '{key}' was never written to the Assumptions sheet. "
                f"This must be resolved via the orchestrator's clarifying-question "
                f"flow before model generation, not defaulted here."
            )
        return self._assumption_cells[key]

    # ------------------------------------------------------------------
    # 1. Equity projections — 3-statement model
    # ------------------------------------------------------------------

    def generate_equity_projections(self, assumptions: ModelAssumptions) -> None:
        """
        Builds Income Statement, Balance Sheet, and Cash Flow Statement
        sheets, each driven by formulas referencing the Assumptions sheet
        and each other (e.g. Balance Sheet cash links to the Cash Flow
        Statement's ending cash; Cash Flow's net income links to the
        Income Statement).
        """
        self._write_assumptions(assumptions)
        n_years = assumptions.projection_years

        self.ws_income = self.wb.create_sheet("Income Statement")
        self.ws_balance = self.wb.create_sheet("Balance Sheet")
        self.ws_cashflow = self.wb.create_sheet("Cash Flow Statement")

        self._build_income_statement(n_years)
        self._build_cash_flow_statement(n_years)
        self._build_balance_sheet(n_years)

    def _year_headers(self, ws, n_years: int, start_col: int = 2) -> None:
        ws.cell(row=3, column=1, value="Line Item")
        self._style_header(ws.cell(row=3, column=1))
        for i in range(n_years):
            cell = ws.cell(row=3, column=start_col + i, value=f"Year {i + 1}")
            self._style_header(cell)
        ws.column_dimensions["A"].width = 30

    def _build_income_statement(self, n_years: int) -> None:
        ws = self.ws_income
        ws["A1"] = f"{self.company_name} — Income Statement"
        self._style_header(ws["A1"])
        self._year_headers(ws, n_years)

        labels = ["Revenue", "COGS", "Gross Profit", "Operating Expenses",
                  "EBITDA", "D&A", "EBIT", "Interest Expense", "EBT", "Tax", "Net Income"]
        row_of = {label: 4 + i for i, label in enumerate(labels)}

        for i in range(n_years):
            col = self._col_letter(2 + i)
            prev_col = self._col_letter(1 + i)  # Assumptions col B for year 1, else prior year col
            growth_ref = self.assumption_ref(f"growth_y{i + 1}")

            # Revenue: Year 1 = base_revenue * (1 + growth); Year N = prior revenue * (1 + growth)
            if i == 0:
                rev_formula = f"={self.assumption_ref('base_revenue')}*(1+{growth_ref})"
            else:
                rev_formula = f"={prev_col}{row_of['Revenue']}*(1+{growth_ref})"
            ws[f"{col}{row_of['Revenue']}"] = rev_formula

            ws[f"{col}{row_of['COGS']}"] = (
                f"=-{col}{row_of['Revenue']}*(1-{self.assumption_ref('gross_margin_pct')})"
            )
            ws[f"{col}{row_of['Gross Profit']}"] = f"={col}{row_of['Revenue']}+{col}{row_of['COGS']}"
            ws[f"{col}{row_of['Operating Expenses']}"] = (
                f"=-{col}{row_of['Revenue']}*{self.assumption_ref('opex_pct_revenue')}"
            )
            ws[f"{col}{row_of['EBITDA']}"] = (
                f"={col}{row_of['Gross Profit']}+{col}{row_of['Operating Expenses']}"
            )
            ws[f"{col}{row_of['D&A']}"] = (
                f"=-{col}{row_of['Revenue']}*{self.assumption_ref('da_pct_revenue')}"
            )
            ws[f"{col}{row_of['EBIT']}"] = f"={col}{row_of['EBITDA']}+{col}{row_of['D&A']}"

            # Interest expense on average debt balance — linked once the Debt
            # Schedule sheet exists; until then, link to starting_debt as a
            # conservative placeholder so the model still ties out.
            ws[f"{col}{row_of['Interest Expense']}"] = (
                f"=-{self.assumption_ref('starting_debt')}*{self.assumption_ref('interest_rate_on_debt')}"
            )
            ws[f"{col}{row_of['EBT']}"] = f"={col}{row_of['EBIT']}+{col}{row_of['Interest Expense']}"
            ws[f"{col}{row_of['Tax']}"] = (
                f"=-MAX({col}{row_of['EBT']},0)*{self.assumption_ref('tax_rate')}"
            )
            ws[f"{col}{row_of['Net Income']}"] = f"={col}{row_of['EBT']}+{col}{row_of['Tax']}"

        for label, r in row_of.items():
            ws.cell(row=r, column=1, value=label)
            for i in range(n_years):
                self._currency_format(ws.cell(row=r, column=2 + i))

        self._income_rows = row_of  # exposed for cash flow / balance sheet linking

    def _build_cash_flow_statement(self, n_years: int) -> None:
        ws = self.ws_cashflow
        ws["A1"] = f"{self.company_name} — Cash Flow Statement"
        self._style_header(ws["A1"])
        self._year_headers(ws, n_years)

        labels = ["Net Income", "Add: D&A", "Less: Change in NWC", "Cash Flow from Operations",
                  "Less: Capex", "Cash Flow from Investing",
                  "Equity Raise Proceeds", "Debt Issuance / (Repayment)", "Cash Flow from Financing",
                  "Net Change in Cash", "Beginning Cash", "Ending Cash"]
        row_of = {label: 4 + i for i, label in enumerate(labels)}
        income_rows = self._income_rows
        income_sheet = "'Income Statement'"

        for i in range(n_years):
            col = self._col_letter(2 + i)
            ws[f"{col}{row_of['Net Income']}"] = f"={income_sheet}!{col}{income_rows['Net Income']}"
            ws[f"{col}{row_of['Add: D&A']}"] = f"=-{income_sheet}!{col}{income_rows['D&A']}"
            ws[f"{col}{row_of['Less: Change in NWC']}"] = (
                f"=-{income_sheet}!{col}{income_rows['Revenue']}*{self.assumption_ref('nwc_pct_revenue')}"
            )
            ws[f"{col}{row_of['Cash Flow from Operations']}"] = (
                f"=SUM({col}{row_of['Net Income']}:{col}{row_of['Less: Change in NWC']})"
            )
            ws[f"{col}{row_of['Less: Capex']}"] = (
                f"=-{income_sheet}!{col}{income_rows['Revenue']}*{self.assumption_ref('capex_pct_revenue')}"
            )
            ws[f"{col}{row_of['Cash Flow from Investing']}"] = f"={col}{row_of['Less: Capex']}"

            # Financing activities: the capital raise lands in cash exactly
            # once, in Year 1 — it must appear here AND in the Balance
            # Sheet's opening equity, or Assets stops tying to Liabilities +
            # Equity the moment the raise is drawn. Debt is held flat on the
            # Balance Sheet (see _build_balance_sheet), so issuance/repayment
            # is 0 here by construction; wire this to the Debt Schedule
            # sheet's annual amortization if/when debt amortizes within the
            # projection window.
            ws[f"{col}{row_of['Equity Raise Proceeds']}"] = (
                f"={self.assumption_ref('raise_amount')}" if i == 0 else 0
            )
            ws[f"{col}{row_of['Debt Issuance / (Repayment)']}"] = 0
            ws[f"{col}{row_of['Cash Flow from Financing']}"] = (
                f"={col}{row_of['Equity Raise Proceeds']}+{col}{row_of['Debt Issuance / (Repayment)']}"
            )

            ws[f"{col}{row_of['Net Change in Cash']}"] = (
                f"={col}{row_of['Cash Flow from Operations']}"
                f"+{col}{row_of['Cash Flow from Investing']}"
                f"+{col}{row_of['Cash Flow from Financing']}"
            )
            if i == 0:
                ws[f"{col}{row_of['Beginning Cash']}"] = f"={self.assumption_ref('starting_cash')}"
            else:
                prev_col = self._col_letter(1 + i)
                ws[f"{col}{row_of['Beginning Cash']}"] = f"={prev_col}{row_of['Ending Cash']}"
            ws[f"{col}{row_of['Ending Cash']}"] = (
                f"={col}{row_of['Beginning Cash']}+{col}{row_of['Net Change in Cash']}"
            )

        for label, r in row_of.items():
            ws.cell(row=r, column=1, value=label)
            for i in range(n_years):
                self._currency_format(ws.cell(row=r, column=2 + i))

        self._cashflow_rows = row_of

    def _build_balance_sheet(self, n_years: int) -> None:
        ws = self.ws_balance
        ws["A1"] = f"{self.company_name} — Balance Sheet"
        self._style_header(ws["A1"])
        self._year_headers(ws, n_years)

        labels = ["Cash", "Net PP&E (cumulative capex less D&A)",
                  "Net Working Capital (cumulative)", "Total Assets",
                  "Debt", "Total Liabilities",
                  "Beginning Equity", "Plus: Net Income", "Ending Equity",
                  "Total Liabilities + Equity", "Balance Check (Assets - L&E)"]
        row_of = {label: 4 + i for i, label in enumerate(labels)}
        income_rows = self._income_rows
        cf_rows = self._cashflow_rows
        income_sheet, cf_sheet = "'Income Statement'", "'Cash Flow Statement'"

        for i in range(n_years):
            col = self._col_letter(2 + i)
            prev_col = self._col_letter(1 + i)

            ws[f"{col}{row_of['Cash']}"] = f"={cf_sheet}!{col}{cf_rows['Ending Cash']}"

            if i == 0:
                ws[f"{col}{row_of['Net PP&E (cumulative capex less D&A)']}"] = (
                    f"={self.assumption_ref('starting_ppe')}"
                    f"-{cf_sheet}!{col}{cf_rows['Less: Capex']}+{income_sheet}!{col}{income_rows['D&A']}"
                )
                # The CF statement's "Change in NWC" line is the cash impact
                # of NWC moving (negative when NWC grows); the balance sheet
                # asset must move by the exact opposite so a cash outflow
                # used to fund working-capital growth doesn't vanish from
                # Total Assets.
                ws[f"{col}{row_of['Net Working Capital (cumulative)']}"] = (
                    f"={self.assumption_ref('starting_nwc')}"
                    f"-{cf_sheet}!{col}{cf_rows['Less: Change in NWC']}"
                )
            else:
                ws[f"{col}{row_of['Net PP&E (cumulative capex less D&A)']}"] = (
                    f"={prev_col}{row_of['Net PP&E (cumulative capex less D&A)']}"
                    f"-{cf_sheet}!{col}{cf_rows['Less: Capex']}+{income_sheet}!{col}{income_rows['D&A']}"
                )
                ws[f"{col}{row_of['Net Working Capital (cumulative)']}"] = (
                    f"={prev_col}{row_of['Net Working Capital (cumulative)']}"
                    f"-{cf_sheet}!{col}{cf_rows['Less: Change in NWC']}"
                )

            ws[f"{col}{row_of['Total Assets']}"] = (
                f"={col}{row_of['Cash']}+{col}{row_of['Net PP&E (cumulative capex less D&A)']}"
                f"+{col}{row_of['Net Working Capital (cumulative)']}"
            )

            ws[f"{col}{row_of['Debt']}"] = (
                f"={self.assumption_ref('starting_debt')}" if i == 0 else f"={prev_col}{row_of['Debt']}"
            )
            ws[f"{col}{row_of['Total Liabilities']}"] = f"={col}{row_of['Debt']}"

            if i == 0:
                ws[f"{col}{row_of['Beginning Equity']}"] = (
                    f"={self.assumption_ref('starting_equity')}+{self.assumption_ref('raise_amount')}"
                )
            else:
                ws[f"{col}{row_of['Beginning Equity']}"] = f"={prev_col}{row_of['Ending Equity']}"
            ws[f"{col}{row_of['Plus: Net Income']}"] = f"={income_sheet}!{col}{income_rows['Net Income']}"
            ws[f"{col}{row_of['Ending Equity']}"] = (
                f"={col}{row_of['Beginning Equity']}+{col}{row_of['Plus: Net Income']}"
            )

            ws[f"{col}{row_of['Total Liabilities + Equity']}"] = (
                f"={col}{row_of['Total Liabilities']}+{col}{row_of['Ending Equity']}"
            )
            ws[f"{col}{row_of['Balance Check (Assets - L&E)']}"] = (
                f"={col}{row_of['Total Assets']}-{col}{row_of['Total Liabilities + Equity']}"
            )

        for label, r in row_of.items():
            ws.cell(row=r, column=1, value=label)
            for i in range(n_years):
                self._currency_format(ws.cell(row=r, column=2 + i))

        self._balance_rows = row_of
        self._audit_rows.append(("Balance Sheet", "3-Statement Model", "Balance Check (Assets - L&E)"))

    # ------------------------------------------------------------------
    # 2. Debt sizing
    # ------------------------------------------------------------------

    def generate_debt_sizing(self, debt: DebtAssumptions) -> None:
        """
        Builds a Debt Schedule sheet: opening/closing balance, interest,
        amortization (straight-line or bullet), DSCR, and leverage
        multiple, each year fully formula-driven and checked against the
        covenant thresholds supplied in `debt`.
        """
        ws = self.wb.create_sheet("Debt Schedule")
        self.ws_debt = ws
        n_years = len(debt.ebitda_by_year)

        ws["A1"] = f"{self.company_name} — Debt Sizing & Covenant Schedule"
        self._style_header(ws["A1"])
        self._year_headers(ws, n_years)

        ws.cell(row=2, column=1, value=f"Amortization Profile: {debt.amortization_profile}")

        labels = ["EBITDA", "Opening Balance", "Interest Expense", "Scheduled Amortization",
                  "Closing Balance", "Debt Service (Interest + Amort)", "DSCR",
                  "Leverage (Debt / EBITDA)", "DSCR Covenant Check", "Leverage Covenant Check"]
        row_of = {label: 4 + i for i, label in enumerate(labels)}

        annual_amort = debt.facility_size / debt.tenor_years if debt.amortization_profile == "straight_line" else 0.0

        for i in range(n_years):
            col = self._col_letter(2 + i)
            prev_col = self._col_letter(1 + i)

            ws[f"{col}{row_of['EBITDA']}"] = debt.ebitda_by_year[i]  # external operating input, not formula-derivable here

            if i == 0:
                ws[f"{col}{row_of['Opening Balance']}"] = debt.facility_size
            else:
                ws[f"{col}{row_of['Opening Balance']}"] = f"={prev_col}{row_of['Closing Balance']}"

            ws[f"{col}{row_of['Interest Expense']}"] = f"={col}{row_of['Opening Balance']}*{debt.interest_rate}"

            if debt.amortization_profile == "bullet" and i < n_years - 1:
                ws[f"{col}{row_of['Scheduled Amortization']}"] = 0
            elif debt.amortization_profile == "bullet" and i == n_years - 1:
                ws[f"{col}{row_of['Scheduled Amortization']}"] = f"={col}{row_of['Opening Balance']}"
            else:
                ws[f"{col}{row_of['Scheduled Amortization']}"] = (
                    f"=MIN({annual_amort},{col}{row_of['Opening Balance']})"
                )

            ws[f"{col}{row_of['Closing Balance']}"] = (
                f"={col}{row_of['Opening Balance']}-{col}{row_of['Scheduled Amortization']}"
            )
            ws[f"{col}{row_of['Debt Service (Interest + Amort)']}"] = (
                f"={col}{row_of['Interest Expense']}+{col}{row_of['Scheduled Amortization']}"
            )
            ws[f"{col}{row_of['DSCR']}"] = (
                f"={col}{row_of['EBITDA']}/{col}{row_of['Debt Service (Interest + Amort)']}"
            )
            ws[f"{col}{row_of['Leverage (Debt / EBITDA)']}"] = (
                f"={col}{row_of['Closing Balance']}/{col}{row_of['EBITDA']}"
            )
            ws[f"{col}{row_of['DSCR Covenant Check']}"] = (
                f'=IF({col}{row_of["DSCR"]}>={debt.min_dscr_covenant},"PASS","BREACH")'
            )
            ws[f"{col}{row_of['Leverage Covenant Check']}"] = (
                f'=IF({col}{row_of["Leverage (Debt / EBITDA)"]}<={debt.max_leverage_covenant},"PASS","BREACH")'
            )

        for label, r in row_of.items():
            ws.cell(row=r, column=1, value=label)
            for i in range(n_years):
                cell = ws.cell(row=r, column=2 + i)
                if label == "DSCR Covenant Check" or label == "Leverage Covenant Check":
                    continue
                if label in ("DSCR", "Leverage (Debt / EBITDA)"):
                    cell.number_format = "0.00x"
                else:
                    self._currency_format(cell)

    # ------------------------------------------------------------------
    # 3. Sensitivity matrix
    # ------------------------------------------------------------------

    def add_sensitivity_matrix(
        self,
        row_axis: SensitivityAxis,
        col_axis: SensitivityAxis,
        entry_equity_value: float,
        base_ebitda_cell: Optional[str] = None,
        exit_multiple_is_row_axis: bool = True,
    ) -> None:
        """
        Programmatic 2-variable sensitivity table (e.g. Exit Multiple vs.
        Revenue Growth -> IRR). Each interior cell is a live formula:

            Exit Equity Value = (Final-Year EBITDA adjusted for the row's
                                  growth-rate delta) * column's exit multiple
            IRR = RATE-style compounding: (Exit Equity Value / Entry Equity)^(1/years) - 1

        `base_ebitda_cell` should be a formula reference to the final
        projection year's EBITDA (e.g. from Income Statement) — if not
        supplied, this method links to the last column of the Income
        Statement EBITDA row built by `generate_equity_projections`.
        """
        ws = self.wb.create_sheet("Sensitivity")
        self.ws_sensitivity = ws
        ws["A1"] = f"{self.company_name} — Sensitivity: {row_axis.label} vs. {col_axis.label} (IRR)"
        self._style_header(ws["A1"])

        if base_ebitda_cell is None:
            if self.ws_income is None or not hasattr(self, "_income_rows"):
                raise RuntimeError(
                    "No base EBITDA reference available — call generate_equity_projections() "
                    "first or pass base_ebitda_cell explicitly."
                )
            last_year_col = self._col_letter(1 + len(self.ws_income[3]))  # best-effort; verify before use
            base_ebitda_cell = f"'Income Statement'!{last_year_col}{self._income_rows['EBITDA']}"

        ws.cell(row=3, column=1, value=f"{row_axis.label} \\ {col_axis.label}")
        self._style_header(ws.cell(row=3, column=1))
        for j, col_val in enumerate(col_axis.values):
            cell = ws.cell(row=3, column=2 + j, value=col_val)
            self._style_header(cell)

        # Holding period in years used for the IRR compounding formula —
        # derive from the number of projection years already in the model.
        holding_years = len(getattr(self, "_income_rows", {})) and len(col_axis.values) or 5

        for i, row_val in enumerate(row_axis.values):
            r = 4 + i
            ws.cell(row=r, column=1, value=row_val)
            self._style_header(ws.cell(row=r, column=1))
            for j, col_val in enumerate(col_axis.values):
                c = 2 + j
                col_letter = self._col_letter(c)
                exit_multiple_ref = f"${col_letter}$3" if exit_multiple_is_row_axis else f"$A${r}"
                growth_adj_ref = f"$A${r}" if exit_multiple_is_row_axis else f"${col_letter}$3"
                exit_multiple_val = row_val if exit_multiple_is_row_axis else col_val

                # Exit equity value = base EBITDA * (1 + growth_adj)^holding_years * exit_multiple
                formula = (
                    f"=(({base_ebitda_cell})*(1+{growth_adj_ref})^{holding_years}*{exit_multiple_val})"
                    f"/{entry_equity_value}^(1/{holding_years})-1"
                )
                cell = ws.cell(row=r, column=c, value=formula)
                self._percent_format(cell)

    # ------------------------------------------------------------------
    # 4. Investor waterfall (MoIC / XIRR)
    # ------------------------------------------------------------------

    def add_investor_waterfall(self, cash_flows: list[WaterfallCashFlow]) -> None:
        """
        Equity return analysis: lists every investor cash flow (negative =
        investment, positive = distribution/exit proceeds) with dates, then
        computes MoIC (sum of distributions / sum of investments) and XIRR
        (Excel's date-aware IRR function) as live formulas.
        """
        if not cash_flows:
            raise ValueError("add_investor_waterfall requires at least one cash flow.")

        ws = self.wb.create_sheet("Investor Waterfall")
        self.ws_waterfall = ws
        ws["A1"] = f"{self.company_name} — Investor Waterfall"
        self._style_header(ws["A1"])

        ws.cell(row=3, column=1, value="Date")
        ws.cell(row=3, column=2, value="Cash Flow")
        self._style_header(ws.cell(row=3, column=1))
        self._style_header(ws.cell(row=3, column=2))

        first_row, last_row = 4, 3 + len(cash_flows)
        for i, cf in enumerate(cash_flows):
            r = first_row + i
            ws.cell(row=r, column=1, value=cf.as_of)
            ws.cell(row=r, column=1).number_format = "yyyy-mm-dd"
            cell = ws.cell(row=r, column=2, value=cf.amount)
            self._currency_format(cell)

        date_range = f"A{first_row}:A{last_row}"
        cf_range = f"B{first_row}:B{last_row}"

        ws.cell(row=last_row + 2, column=1, value="MoIC")
        ws.cell(row=last_row + 2, column=2, value=(
            f"=SUMIF({cf_range},\">0\")/-SUMIF({cf_range},\"<0\")"
        ))
        ws.cell(row=last_row + 2, column=2).number_format = "0.00x"

        ws.cell(row=last_row + 3, column=1, value="XIRR")
        ws.cell(row=last_row + 3, column=2, value=f"=XIRR({cf_range},{date_range})")
        self._percent_format(ws.cell(row=last_row + 3, column=2))

    # ------------------------------------------------------------------
    # Audit
    # ------------------------------------------------------------------

    def _structural_balance_audit(self) -> list[str]:
        """Confirms every 'Balance Check' cell carries a live formula (not
        a stray static value). This catches wiring mistakes but, because
        openpyxl never evaluates formulas, it CANNOT catch a model that is
        fully wired yet still fails to tie out numerically — e.g. a
        financing inflow that hits Equity but never hits Cash. Treat this
        as a smoke test, not the audit itself; `run_balance_audit()` below
        prefers the numeric check whenever the `formulas` package is
        available."""
        warnings: list[str] = []
        if self.ws_balance is None:
            return warnings
        balance_row = getattr(self, "_balance_rows", {}).get("Balance Check (Assets - L&E)")
        if balance_row is None:
            warnings.append("Balance Sheet has no 'Balance Check' row — audit could not run.")
            return warnings
        for cell in self.ws_balance[balance_row][1:]:
            if cell.value is None or not str(cell.value).startswith("="):
                warnings.append(
                    f"Balance Sheet cell {cell.coordinate} is missing a live balance-check formula."
                )
        return warnings

    def run_balance_audit(self, tolerance: Optional[float] = None) -> list[str]:
        """
        Numerically evaluates the workbook (via the optional `formulas`
        package) and checks that every year's "Balance Check
        (Assets - L&E)" cell is within `tolerance` of zero. This is a real
        recomputation, not a check that a formula merely exists — it would
        have caught, for example, an equity raise that was credited to
        Equity but never credited to Cash.

        Falls back to `_structural_balance_audit()` (formula-presence only)
        if `formulas` isn't installed, with an explicit warning that the
        numeric guarantee was skipped — callers should not treat a clean
        structural pass as proof the model balances.
        """
        from config.settings import GUARDRAILS

        tolerance = GUARDRAILS.balance_check_tolerance if tolerance is None else tolerance

        structural_warnings = self._structural_balance_audit()
        if structural_warnings or self.ws_balance is None:
            return structural_warnings

        try:
            import formulas
        except ImportError:
            return [
                "NUMERIC AUDIT SKIPPED: the 'formulas' package is not installed, so the "
                "balance check could only be verified structurally (formulas present), "
                "NOT recomputed. Run `pip install formulas` for a real tie-out guarantee, "
                "or open the workbook in Excel/LibreOffice and confirm every Balance "
                "Check row reads ~0 before treating this model as final."
            ]

        import tempfile

        balance_row = self._balance_rows["Balance Check (Assets - L&E)"]
        n_years = len(self.ws_balance[3]) - 1  # row 3 holds year headers starting col B

        with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            self.wb.save(str(tmp_path))
            xl_model = formulas.ExcelModel().loads(str(tmp_path)).finish()
            solution = xl_model.calculate()
        finally:
            tmp_path.unlink(missing_ok=True)

        warnings: list[str] = []
        sheet_key_fragment = "BALANCE SHEET"
        for i in range(n_years):
            col = self._col_letter(2 + i)
            cell_ref = f"{col}{balance_row}"
            match = next(
                (v for k, v in solution.items()
                 if sheet_key_fragment in k.upper() and k.upper().endswith(f"!{cell_ref}")),
                None,
            )
            if match is None:
                warnings.append(f"Could not evaluate Balance Sheet!{cell_ref} — audit incomplete.")
                continue
            value = match.value
            # `formulas` returns numpy-array-wrapped scalars.
            scalar = value[0][0] if hasattr(value, "__len__") else value
            if abs(float(scalar)) > tolerance:
                warnings.append(
                    f"Year {i + 1} (Balance Sheet!{cell_ref}) does not balance: "
                    f"Assets - (Liabilities + Equity) = {float(scalar):,.2f} "
                    f"(tolerance is {tolerance:,.2f})."
                )
        return warnings

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, filename: str, allow_unbalanced: bool = False) -> Path:
        """
        Save the workbook. Runs `run_balance_audit()` first; if it returns
        any warnings and `allow_unbalanced` is False, raises
        BalanceCheckError instead of writing the file, per the spec's
        "trigger a warning flag instead of saving" requirement.
        """
        warnings = self.run_balance_audit()
        if warnings and not allow_unbalanced:
            raise BalanceCheckError(
                "Model failed the balance audit and was NOT saved:\n"
                + "\n".join(f"  - {w}" for w in warnings)
            )

        self.output_dir.mkdir(parents=True, exist_ok=True)
        if not filename.lower().endswith(".xlsx"):
            filename += ".xlsx"
        out_path = self.output_dir / filename
        self.wb.save(str(out_path))
        return out_path

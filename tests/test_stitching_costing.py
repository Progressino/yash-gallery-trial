"""Stitching Costing module smoke tests."""
import pandas as pd
import pytest

from backend.db import stitching_db
from backend.db.stitching_db import init_db, get_sheet_df, save_sheet_df
from backend.services import stitching_costing as svc


@pytest.fixture(autouse=True)
def isolated_stitching_db(tmp_path, monkeypatch):
    path = tmp_path / "stitch_test.db"
    monkeypatch.setenv("STITCHING_DB_PATH", str(path))
    monkeypatch.setattr(stitching_db, "_DB", str(path))
    init_db()


def test_stitching_init_and_dashboard():
    for key in stitching_db.DATA_KEYS:
        df = get_sheet_df(key)
        assert df is not None
    dash = svc.dashboard_summary("2026-05-15")
    assert "metrics" in dash
    assert dash["metrics"]["total_karigar"] >= 1


def test_save_production_entry_infers_single_operation():
    save_sheet_df(
        "style_master",
        pd.DataFrame([{"Style": "SKU-SINGLE", "Operation": "Stitch", "Target": 80, "Rate_Rs": 3.0}]),
    )
    out = svc.save_production_entry(
        date_str="2026-05-15",
        karigar_id="K001",
        karigar_name="Test",
        challan_no="CH-1",
        style="SKU-SINGLE",
        hour_entries=[{"hour_col": "H_09_10", "operation": "", "pieces": 25}],
    )
    assert out["ok"] is True
    pl = get_sheet_df("production_log")
    assert int(pl.iloc[-1]["Total_Pieces"]) == 25


def test_master_dedupe_and_delete():
    svc.add_style_operation_row("SKU-X", "Cut", 100, 2.5)
    dup = svc.add_style_operation_row("SKU-X", "Cut", 100, 2.5)
    assert dup["ok"] is False
    out = svc.delete_master_rows("style_master", [{"Style": "SKU-X", "Operation": "Cut"}])
    assert out["ok"] is True
    assert out["removed"] == 1


def test_dashboard_many_karigars_uses_batch_rates():
    """Dashboard must not call get_daily_rate_for_date per row (was minutes / timeout)."""
    karigars = [
        {
            "Karigar_ID": f"K{i:04d}",
            "Name": f"Karigar {i}",
            "Skill": "Stitching",
            "Daily_Rate_Rs": 400 + (i % 50),
        }
        for i in range(250)
    ]
    save_sheet_df("karigar_master", pd.DataFrame(karigars))
    import time

    t0 = time.perf_counter()
    dash = svc.dashboard_summary("2026-05-15")
    elapsed = time.perf_counter() - t0
    assert dash["metrics"]["total_karigar"] == 250
    assert len(dash["karigar_status"]) == 250
    assert elapsed < 3.0


def test_merge_sheet_keeps_server_and_adds_incoming():
    save_sheet_df(
        "style_master",
        pd.DataFrame([{"Style": "KEEP-ME", "Operation": "Cut", "Target": 100, "Rate_Rs": 2.0}]),
    )
    incoming = pd.DataFrame(
        [
            {"Style": "KEEP-ME", "Operation": "Cut", "Target": 999, "Rate_Rs": 9.0},
            {"Style": "FROM-FILE", "Operation": "Stitch", "Target": 80, "Rate_Rs": 4.0},
        ]
    )
    merged = svc.merge_sheet_dataframes("style_master", get_sheet_df("style_master"), incoming)
    assert len(merged) == 2
    keep = merged[merged["Style"] == "KEEP-ME"].iloc[0]
    assert int(keep["Target"]) == 100
    assert "FROM-FILE" in set(merged["Style"].astype(str))


def test_import_merge_mode_via_router_logic():
    save_sheet_df("style_master", pd.DataFrame([{"Style": "A", "Operation": "Op1", "Target": 1, "Rate_Rs": 1.0}]))
    existing = get_sheet_df("style_master")
    incoming = pd.DataFrame([{"Style": "B", "Operation": "Op2", "Target": 2, "Rate_Rs": 2.0}])
    out = svc.merge_sheet_dataframes("style_master", existing, incoming)
    save_sheet_df("style_master", out)
    df = get_sheet_df("style_master")
    assert len(df) == 2
    assert set(df["Style"].astype(str)) == {"A", "B"}


def test_looks_like_seed_only_master():
    assert svc.looks_like_seed_only_master() is True
    save_sheet_df(
        "style_master",
        pd.DataFrame([{"Style": "BRAND-NEW-STYLE", "Operation": "Cut", "Target": 1, "Rate_Rs": 1.0}]),
    )
    assert svc.looks_like_seed_only_master() is False


def test_karigar_rate_by_date():
    svc.add_karigar_master("K099", "Test Karigar", "Stitching", 400.0, "2026-05-01")
    svc.update_karigar_master("K099", daily_rate_rs=500.0, effective_from="2026-05-10")
    assert svc.get_daily_rate_for_date("K099", "2026-05-05") == 400.0
    assert svc.get_daily_rate_for_date("K099", "2026-05-15") == 500.0
    svc.delete_master_rows("karigar_master", [{"Karigar_ID": "K099"}])


def test_resolve_hour_pieces_sticker_and_pl_sign():
    assert svc.resolve_hour_pieces({"sticker_in": 10, "sticker_out": 5, "manual_pieces": False}) == 5
    assert svc.resolve_hour_pieces({"sticker_in": 10, "sticker_out": 20, "manual_pieces": False}) == 10
    assert svc.resolve_hour_pieces({"sticker_in": 10, "sticker_out": 0, "manual_pieces": False}) == 10
    assert svc.resolve_hour_pieces({"sticker_in": 0, "sticker_out": 25, "manual_pieces": False}) == 25
    assert svc.resolve_hour_pieces({"sticker_in": 0, "sticker_out": 0, "pieces": 12, "manual_pieces": True}) == 12


def test_resolve_session_hour_pieces_cumulative_out():
    entries = [
        {"hour_col": "H_09_10", "operation": "Astin Attach", "sticker_out": 30, "manual_pieces": False},
        {"hour_col": "H_10_11", "operation": "Astin Attach", "sticker_out": 55, "manual_pieces": False},
        {"hour_col": "H_11_12", "operation": "Astin Attach", "sticker_out": 95, "manual_pieces": False},
    ]
    pcs = svc.resolve_session_hour_pieces(entries)
    assert pcs["H_09_10"] == 30
    assert pcs["H_10_11"] == 25
    assert pcs["H_11_12"] == 40
    assert sum(pcs.values()) == 95


def test_financial_audit_caps_day_budget():
    save_sheet_df(
        "style_master",
        pd.DataFrame([{"Style": "SKU-CAP", "Operation": "Op", "Target": 30, "Rate_Rs": 2.0}]),
    )
    out = svc.save_production_entry(
        date_str="2026-05-21",
        karigar_id="K200",
        karigar_name="Cap Test",
        challan_no="CH-CAP",
        style="SKU-CAP",
        hour_entries=[
            {"hour_col": "H_09_10", "operation": "Op", "pieces": 200, "manual_pieces": True},
            {"hour_col": "H_10_11", "operation": "Op", "pieces": 125, "manual_pieces": True},
        ],
    )
    assert out["ok"] is True
    pl = get_sheet_df("production_log")
    row = pl[pl["Karigar_ID"].astype(str) == "K200"].iloc[-1]
    assert float(row["Budgeted_Expense_Rs"]) <= 480.01
    assert float(row["Budgeted_Expense_Rs"]) > 400
    budgeted = 100.0
    actual = 80.0
    assert round(budgeted - actual, 2) == 20.0


def test_stitching_save_production_entry():
    out = svc.save_production_entry(
        date_str="2026-05-15",
        karigar_id="K001",
        karigar_name="Ramesh Kumar",
        challan_no="10220-2526",
        style="1894YKDGREEN",
        hour_entries=[
            {"hour_col": "H_09_10", "operation": "Cutting", "pieces": 12},
            {"hour_col": "H_10_11", "operation": "Cutting", "pieces": 8},
        ],
    )
    assert out["ok"] is True
    pl = get_sheet_df("production_log")
    assert not pl.empty
    assert int(pl["Total_Pieces"].sum()) >= 20
    row = pl.iloc[-1]
    assert float(row["PL_Rs"]) == round(float(row["Budgeted_Expense_Rs"]) - float(row["Actual_Expense_Rs"]), 2)


def test_save_production_entry_sticker_pieces():
    save_sheet_df(
        "style_master",
        pd.DataFrame([{"Style": "SKU-ST", "Operation": "Stitch", "Target": 80, "Rate_Rs": 3.0}]),
    )
    out = svc.save_production_entry(
        date_str="2026-05-15",
        karigar_id="K001",
        karigar_name="Test",
        challan_no="CH-ST",
        style="SKU-ST",
        hour_entries=[
            {
                "hour_col": "H_09_10",
                "operation": "Stitch",
                "sticker_in": 10,
                "sticker_out": 5,
                "manual_pieces": False,
                "pieces": 0,
            },
        ],
    )
    assert out["ok"] is True
    pl = get_sheet_df("production_log")
    assert int(pl.iloc[-1]["H_09_10"]) == 5
    assert int(pl.iloc[-1]["SI_H_09_10"]) == 10
    assert int(pl.iloc[-1]["SO_H_09_10"]) == 5


def test_stitching_performance_report():
    from backend.services.stitching_costing import performance_report

    save_sheet_df(
        "production_log",
        pd.DataFrame(
            [
                {
                    "Date": "2026-05-10",
                    "Karigar_ID": "K001",
                    "Karigar_Name": "Ramesh",
                    "Total_Pieces": 50,
                    "Piece_Value_Rs": 500,
                    "Efficiency_%": 90,
                }
            ]
        ),
    )
    save_sheet_df(
        "karigar_attendance",
        pd.DataFrame(
            [
                {
                    "Date": "2026-05-10",
                    "E_Code": "K001",
                    "Name": "Ramesh",
                    "Payable_Hrs": 8,
                    "Total_Pay": 400,
                }
            ]
        ),
    )
    out = performance_report("2026-05-01", "2026-05-15")
    assert out["ok"] is True
    assert out["rows"]
    assert out["summary"]["net_surplus"] == 100.0


def test_stitching_admin_and_style_update():
    from backend.db.stitching_db import verify_admin_password, change_admin_password
    from backend.services.stitching_costing import update_style_operation

    assert verify_admin_password("admin123") is True
    out = update_style_operation("1894YKDGREEN", "Cutting", target=130, rate_rs=2.75)
    assert out["ok"] is True
    ch = change_admin_password("admin123", "admin123")
    assert ch["ok"] is True


def test_stitching_style_costing_report():
    rep = svc.style_costing_report(month="All", style="All", party="All")
    assert "summary" in rep
    assert "rows" in rep


def test_style_master_report_totals_and_views():
    save_sheet_df(
        "style_master",
        pd.DataFrame(
            [
                {"Style": "STYLE-R", "Operation": "Stitch", "Target": 80, "Rate_Rs": 5},
                {"Style": "STYLE-R", "Operation": "Finish", "Target": 60, "Rate_Rs": 3},
            ]
        ),
    )
    save_sheet_df(
        "production_log",
        pd.DataFrame(
            [
                {
                    "Date": "2026-05-10",
                    "Style": "STYLE-R",
                    "Operation": "Stitch",
                    "Karigar_ID": "K1",
                    "Karigar_Name": "Ali",
                    "Challan_No": "CH-1",
                    "Total_Pieces": 50,
                    "Efficiency_%": 90,
                    "Piece_Value_Rs": 250,
                    "Budgeted_Expense_Rs": 240,
                    "Actual_Expense_Rs": 250,
                    "PL_Rs": -10,
                }
            ]
        ),
    )
    save_sheet_df(
        "challan_master",
        pd.DataFrame(
            [
                {
                    "Challan_No": "CH-1",
                    "Style": "STYLE-R",
                    "Party": "P1",
                    "Total_Qty": 100,
                    "Received_Qty": 80,
                    "Rate_Per_Pc": 20,
                    "Deposit_Rs": 0,
                    "Date": "2026-05-01",
                }
            ]
        ),
    )
    full = svc.style_master_report("STYLE-R", date_from="2026-05-01", date_to="2026-05-31", view="full")
    assert full["ok"] is True
    assert full["totals"]["master_operations"] == 2
    assert full["totals"]["labour_rate_per_piece_rs"] == 8.0
    assert full["totals"]["production_pieces"] == 50
    assert full["master"]["totals"]["sum_rate_rs"] == 8.0
    assert len(full["production"]["by_operation"]) >= 1
    assert len(full["costing"]["challans"]) >= 1

    master_only = svc.style_master_report("STYLE-R", view="master")
    assert "master" in master_only
    assert "production" not in master_only


def test_style_costing_uses_received_qty_for_party_value():
    save_sheet_df(
        "challan_master",
        pd.DataFrame(
            [
                {
                    "Challan_No": "CH-90",
                    "Style": "STYLE-A",
                    "Party": "Party1",
                    "Total_Qty": 100,
                    "Received_Qty": 90,
                    "Rate_Per_Pc": 10,
                    "Deposit_Rs": 0,
                    "Date": "2026-05-01",
                }
            ]
        ),
    )
    save_sheet_df(
        "style_master",
        pd.DataFrame([{"Style": "STYLE-A", "Operation": "Stitch", "Target": 80, "Rate_Rs": 5}]),
    )
    rep = svc.style_costing_report(month="All", style="STYLE-A", party="All")
    row = next(r for r in rep["rows"] if r["Challan_No"] == "CH-90")
    assert float(row["Party_Value_Ordered_Rs"]) == 1000.0
    assert float(row["Party_Value_Received_Rs"]) == 900.0
    assert float(row["Party_Value_Rs"]) == 900.0
    assert int(row["Pending"]) == 10


def test_compute_financial_audit_sop_examples():
    fin = svc.compute_financial_audit(100, 110, 520)
    assert fin["budget_rate_per_piece"] == 4.8
    assert fin["budgeted_amount"] == 528.0
    assert fin["actual_amount"] == 520.0
    assert fin["pl_rs"] == 8.0

    fin_low = svc.compute_financial_audit(100, 70, 520)
    assert fin_low["budgeted_amount"] == 336.0
    assert fin_low["pl_rs"] == -184.0

    fin_side = svc.compute_financial_audit(20, 20, 350)
    assert fin_side["budget_rate_per_piece"] == 24.0
    assert fin_side["budgeted_amount"] == 480.0
    assert fin_side["actual_amount"] == 350.0
    assert fin_side["pl_rs"] == 130.0


def test_compute_formula_ltl_sop_examples():
    assert svc.ltl_tolerance_pct_for_rate(250) == 35.0
    assert svc.ltl_tolerance_pct_for_rate(350) == 12.0
    assert svc.compute_formula_ltl(100, 520) == 95
    assert svc.compute_formula_ltl(100, 200) == 27
    assert svc.compute_formula_ltl(20, 350) == 13
    assert svc.compute_formula_ltl(20, 500) == 18


def test_target_control_preview_supports_weekly_monthly_period():
    save_sheet_df(
        "style_master",
        pd.DataFrame([{"Style": "SKU-P", "Operation": "Stitch", "Target": 100, "Rate_Rs": 3.0, "Operation_Type": "Hard"}]),
    )
    save_sheet_df(
        "karigar_master",
        pd.DataFrame([{"Karigar_ID": "K999", "Name": "P", "Skill": "Stitching", "Daily_Rate_Rs": 300}]),
    )
    weekly = svc.target_control_preview("2026-05-25", style="SKU-P", karigar_id="K999", period="weekly")
    assert weekly["period"] == "weekly"
    assert weekly["period_days"] == 6
    assert weekly["rows"]
    row = weekly["rows"][0]
    assert row["Operation_Type"] == "Hard"
    assert int(row["Final_Applied_LTL_Period"]) == int(row["Final_Applied_LTL"]) * 6

    monthly = svc.target_control_preview("2026-05-25", style="SKU-P", karigar_id="K999", period="monthly")
    assert monthly["period"] == "monthly"
    assert monthly["period_days"] == 26


def test_add_style_operation_accepts_operation_type():
    out = svc.add_style_operation_row("SKU-OT", "Press", 60, 2.0, operation_type="Easy")
    assert out["ok"] is True
    sm = get_sheet_df("style_master")
    hit = sm[(sm["Style"].astype(str) == "SKU-OT") & (sm["Operation"].astype(str) == "Press")]
    assert not hit.empty
    assert str(hit.iloc[0].get("Operation_Type", "")) == "Easy"


def test_delete_challan():
    save_sheet_df(
        "challan_master",
        pd.DataFrame([{"Challan_No": "DEL-1", "Style": "S1", "Party": "P", "Total_Qty": 10}]),
    )
    out = svc.delete_challan("DEL-1")
    assert out["ok"] is True
    assert get_sheet_df("challan_master").empty


def test_resolve_applied_ltl_manual_override_precedence():
    save_sheet_df(
        "style_master",
        pd.DataFrame([{"Style": "1065YKBLL", "Operation": "Gala Piping", "Target": 100, "Rate_Rs": 2.0}]),
    )
    save_sheet_df(
        "karigar_master",
        pd.DataFrame([{"Karigar_ID": "944", "Name": "Soniya", "Skill": "Stitching", "Daily_Rate_Rs": 200}]),
    )
    svc.upsert_ltl_override("1065YKBLL", "Gala Piping", "944", 40)
    out = svc.resolve_applied_ltl("1065YKBLL", "Gala Piping", "944", as_of_date="2026-05-21", base_target=100)
    assert out["formula_ltl"] == 27
    assert out["applied_ltl"] == 40
    assert out["target_type"] == "Manual Override"
    svc.upsert_ltl_override("1065YKBLL", "Gala Piping", "944", None)


def test_save_production_entry_persists_applied_ltl():
    save_sheet_df(
        "style_master",
        pd.DataFrame([{"Style": "SKU-LTL", "Operation": "Side", "Target": 20, "Rate_Rs": 3.0}]),
    )
    save_sheet_df(
        "karigar_master",
        pd.DataFrame([{"Karigar_ID": "823", "Name": "Suman", "Skill": "Stitching", "Daily_Rate_Rs": 350}]),
    )
    svc.save_production_entry(
        date_str="2026-05-21",
        karigar_id="823",
        karigar_name="Suman",
        challan_no="CH-LTL",
        style="SKU-LTL",
        hour_entries=[{"hour_col": "H_09_10", "operation": "Side", "pieces": 15}],
    )
    pl = get_sheet_df("production_log")
    row = pl.iloc[-1]
    assert int(row["Applied_LTL"]) == 13
    assert int(row["Base_Target"]) == 20
    assert int(row["Formula_LTL"]) == 13


def test_save_production_entry_replaces_same_session_on_resave():
    """Correcting and re-saving must update rows, not append duplicates."""
    save_sheet_df(
        "style_master",
        pd.DataFrame([{"Style": "SKU-UP", "Operation": "Astin Attach", "Target": 30, "Rate_Rs": 2.0}]),
    )
    base = dict(
        date_str="2026-05-21",
        karigar_id="K100",
        karigar_name="Test Worker",
        challan_no="1107-2627",
        style="SKU-UP",
    )
    svc.save_production_entry(
        **base,
        hour_entries=[{"hour_col": "H_09_10", "operation": "Astin Attach", "pieces": 20}],
    )
    svc.save_production_entry(
        **base,
        hour_entries=[{"hour_col": "H_09_10", "operation": "Astin Attach", "pieces": 30}],
    )
    pl = get_sheet_df("production_log")
    mask = (
        (pl["Date"].astype(str) == "2026-05-21")
        & (pl["Karigar_ID"].astype(str) == "K100")
        & (pl["Challan_No"].astype(str) == "1107-2627")
        & (pl["Style"].astype(str) == "SKU-UP")
    )
    subset = pl[mask]
    assert len(subset) == 1, f"expected 1 row after resave, got {len(subset)}"
    assert int(subset.iloc[0]["Total_Pieces"]) == 30
    assert int(subset.iloc[0]["H_09_10"]) == 30


def test_save_production_entry_normalizes_operation_whitespace():
    save_sheet_df(
        "style_master",
        pd.DataFrame([{"Style": "SKU-WS", "Operation": "Cutting", "Target": 10, "Rate_Rs": 1.0}]),
    )
    svc.save_production_entry(
        date_str="2026-05-21",
        karigar_id="K101",
        karigar_name="T",
        challan_no="CH-1",
        style="SKU-WS",
        hour_entries=[{"hour_col": "H_09_10", "operation": " Cutting ", "pieces": 5}],
    )
    svc.save_production_entry(
        date_str="2026-05-21",
        karigar_id="K101",
        karigar_name="T",
        challan_no="CH-1",
        style="SKU-WS",
        hour_entries=[
            {"hour_col": "H_09_10", "operation": "cutting", "pieces": 5},
            {"hour_col": "H_10_11", "operation": "Cutting", "pieces": 7},
        ],
    )
    pl = get_sheet_df("production_log")
    mask = (pl["Karigar_ID"].astype(str) == "K101") & (pl["Style"].astype(str) == "SKU-WS")
    assert len(pl[mask]) == 1
    row = pl[mask].iloc[0]
    assert int(row["H_09_10"]) == 5
    assert int(row["H_10_11"]) == 7


def test_stitching_production_entry_reports():
    svc.save_production_entry(
        date_str="2026-05-15",
        karigar_id="K001",
        karigar_name="Ramesh Kumar",
        challan_no="10220-2526",
        style="1894YKDGREEN",
        hour_entries=[
            {"hour_col": "H_09_10", "operation": "Cutting", "pieces": 12},
            {"hour_col": "H_10_11", "operation": "Cutting", "pieces": 8},
        ],
    )
    rep = svc.production_entry_reports("2026-05-15", "K001")
    assert len(rep["history"]) >= 1
    assert len(rep["report1"]) >= 1
    r1 = rep["report1"][0]
    assert r1["Date"] == "2026-05-15"
    assert r1.get("Save_Time")
    assert r1["Total_Pieces"] >= 20
    assert r1["Style"] == "1894YKDGREEN"
    assert float(r1["Daily_Salary_Rs"]) > 0
    assert float(r1["Hourly_Salary_Rs"]) > 0
    assert float(r1["Budget_Rate_Per_Piece"]) > 0
    assert float(r1["Budgeted_Expense_Rs"]) > 0
    assert float(r1["Actual_Expense_Rs"]) > 0
    assert "Profit_Loss" in r1
    if rep["report2_summary"]:
        assert rep["report2_summary"][0]["Style"] == "1894YKDGREEN"
        assert float(rep["report2_summary"][0]["Daily_Salary_Rs"]) > 0
    if rep["report2_hourly"]:
        assert rep["report2_hourly"][0]["Date"] == "2026-05-15"
        assert rep["report2_hourly"][0].get("Save_Time")
        assert rep["report2_hourly"][0]["Style"] == "1894YKDGREEN"
        assert float(rep["report2_hourly"][0]["Hourly_Salary_Rs"]) > 0


def test_save_production_entry_replaces_when_style_case_differs():
    save_sheet_df(
        "style_master",
        pd.DataFrame([{"Style": "1894YKDGREEN", "Operation": "Cutting", "Target": 30, "Rate_Rs": 2.0}]),
    )
    base = dict(
        date_str="2026-05-21",
        karigar_id="K200",
        karigar_name="Case Test",
        challan_no="CH-200",
    )
    svc.save_production_entry(
        **base,
        style="1894ykdgreen",
        hour_entries=[{"hour_col": "H_09_10", "operation": "Cutting", "pieces": 10}],
    )
    svc.save_production_entry(
        **base,
        style="1894YKDGREEN",
        hour_entries=[{"hour_col": "H_09_10", "operation": "Cutting", "pieces": 18}],
    )
    pl = get_sheet_df("production_log")
    mask = (pl["Karigar_ID"].astype(str) == "K200") & (
        pl["Style"].astype(str).str.lower() == "1894ykdgreen"
    )
    assert len(pl[mask]) == 1
    assert int(pl[mask].iloc[0]["Total_Pieces"]) == 18


def test_production_entry_reports_dedupes_legacy_duplicate_rows():
    save_sheet_df(
        "style_master",
        pd.DataFrame([{"Style": "SKU-DUP", "Operation": "Op1", "Target": 10, "Rate_Rs": 1.0}]),
    )
    save_sheet_df(
        "production_log",
        pd.DataFrame(
            [
                {
                    "Date": "2026-05-22",
                    "Karigar_ID": "K9",
                    "Karigar_Name": "Dup",
                    "Challan_No": "C1",
                    "Style": "SKU-DUP",
                    "Operation": "Op1",
                    "H_09_10": 5,
                    "Total_Pieces": 5,
                    "Rate_Rs": 1.0,
                    "Daily_Rate_Rs": 480.0,
                    "Save_Time": "2026-05-22 09:00:00",
                },
                {
                    "Date": "2026-05-22",
                    "Karigar_ID": "K9",
                    "Karigar_Name": "Dup",
                    "Challan_No": "C1",
                    "Style": "sku-dup",
                    "Operation": "Op1",
                    "H_09_10": 12,
                    "Total_Pieces": 12,
                    "Rate_Rs": 1.0,
                    "Daily_Rate_Rs": 480.0,
                    "Save_Time": "2026-05-22 11:00:00",
                },
            ]
        ),
    )
    rep = svc.production_entry_reports("2026-05-22", "K9")
    assert len(rep["report1"]) == 1
    assert int(rep["report1"][0]["Total_Pieces"]) == 12
    assert float(rep["report2_hourly"][0]["Hourly_Salary_Rs"]) == 60.0


def test_rename_karigar_id_updates_references():
    save_sheet_df(
        "karigar_master",
        pd.DataFrame([{"Karigar_ID": "K001", "Name": "Ali", "Skill": "Stitch", "Daily_Rate_Rs": 400}]),
    )
    save_sheet_df(
        "employee_master",
        pd.DataFrame([{"E_Code": "K001", "Name": "Ali", "Type": "Karigar", "Daily_Rate_Rs": 400}]),
    )
    save_sheet_df(
        "production_log",
        pd.DataFrame([{"Date": "2026-05-15", "Karigar_ID": "K001", "Challan_No": "CH-1", "Total_Pieces": 10}]),
    )
    save_sheet_df(
        "karigar_attendance",
        pd.DataFrame([{"Date": "2026-05-15", "E_Code": "K001", "Status": "P"}]),
    )
    out = svc.rename_karigar_id("K001", "K099")
    assert out["ok"] is True
    assert get_sheet_df("karigar_master").iloc[0]["Karigar_ID"] == "K099"
    assert get_sheet_df("employee_master").iloc[0]["E_Code"] == "K099"
    assert get_sheet_df("production_log").iloc[0]["Karigar_ID"] == "K099"
    assert get_sheet_df("karigar_attendance").iloc[0]["E_Code"] == "K099"


def test_challan_snapshot_and_production_log_description():
    save_sheet_df(
        "challan_master",
        pd.DataFrame(
            [
                {
                    "Challan_No": "CH-100",
                    "Party": "ABC Garments",
                    "Style": "STYLE-X",
                    "Total_Qty": 200,
                    "Received_Qty": 150,
                    "Rate_Per_Pc": 35,
                }
            ]
        ),
    )
    snap = svc.challan_snapshot("CH-100")
    assert snap["Party"] == "ABC Garments"
    assert "ABC Garments" in snap["Challan_Description"]
    assert "STYLE-X" in snap["Challan_Description"]
    assert "₹35" in snap["Challan_Description"]

    save_sheet_df(
        "style_master",
        pd.DataFrame([{"Style": "STYLE-X", "Operation": "Stitch", "Target": 80, "Rate_Rs": 3.0}]),
    )
    out = svc.save_production_entry(
        date_str="2026-05-15",
        karigar_id="K001",
        karigar_name="Test",
        challan_no="CH-100",
        style="STYLE-X",
        hour_entries=[{"hour_col": "H_09_10", "operation": "Stitch", "pieces": 10}],
    )
    assert out["ok"] is True
    pl = get_sheet_df("production_log")
    row = pl.iloc[-1]
    assert row["Challan_Party"] == "ABC Garments"
    assert "STYLE-X" in str(row["Challan_Description"])

    rep = svc.production_entry_reports("2026-05-15", "K001")
    assert rep["report1"][0]["Challan_Description"]

    detail = svc.challan_detail_report("CH-100")
    assert detail["ok"] is True
    assert detail["master"]["Style"] == "STYLE-X"
    assert detail["production"]["summary"]["pieces"] >= 10
    assert detail["costing"]["Challan_No"] == "CH-100"


def test_sunday_production_report_uses_six_hour_salary_basis():
    """Sunday costing: hourly salary = daily ÷ 6 (09:00–16:00 shift)."""
    save_sheet_df(
        "style_master",
        pd.DataFrame([{"Style": "SKU-SUN", "Operation": "Stitch", "Target": 80, "Rate_Rs": 3.0}]),
    )
    save_sheet_df(
        "karigar_master",
        pd.DataFrame([{"Karigar_ID": "K001", "Name": "Sun", "Skill": "Stitch", "Daily_Rate_Rs": 480}]),
    )
    out = svc.save_production_entry(
        date_str="2026-06-07",
        karigar_id="K001",
        karigar_name="Sun",
        challan_no="CH-SUN",
        style="SKU-SUN",
        hour_entries=[
            {"hour_col": "H_09_10", "operation": "Stitch", "pieces": 10},
            {"hour_col": "H_10_11", "operation": "Stitch", "pieces": 10},
        ],
    )
    assert out["ok"] is True
    rep = svc.production_entry_reports("2026-06-07", "K001")
    assert float(rep["report2_hourly"][0]["Hourly_Salary_Rs"]) == round(480 / 6, 2)
    assert int(rep["report1"][0]["Working_Hours"]) == 2


def test_completed_style_costing_finalize_flow():
    """Style 1008: internal stitching 60. Outsider cost is informational only — not added to Actual_Overall."""
    save_sheet_df(
        "style_master",
        pd.DataFrame([{"Style": "1008", "Operation": "Stitching", "Target": 80, "Rate_Rs": 3.0}]),
    )
    save_sheet_df(
        "challan_master",
        pd.DataFrame(
            [
                {
                    "Challan_No": "CH-1008",
                    "Style": "1008",
                    "Party": "Test",
                    "Total_Qty": 10,
                    "Received_Qty": 10,
                    "Rate_Per_Pc": 100,
                    "Deposit_Rs": 0,
                    "Date": "2026-06-01",
                }
            ]
        ),
    )
    save_sheet_df(
        "karigar_master",
        pd.DataFrame([{"Karigar_ID": "K001", "Name": "Ramesh", "Skill": "Stitching", "Daily_Rate_Rs": 480}]),
    )
    save_sheet_df(
        "production_log",
        pd.DataFrame(
            [
                {
                    "Date": "2026-06-02",
                    "Style": "1008",
                    "Operation": "Stitching",
                    "Karigar_ID": "K001",
                    "Karigar_Name": "Ramesh",
                    "Challan_No": "CH-1008",
                    "H_09_10": 10,
                    "Total_Pieces": 10,
                    "Rate_Rs": 6.0,
                    "Piece_Value_Rs": 60.0,
                    "Daily_Rate_Rs": 480,
                }
            ]
        ),
    )

    rep = svc.completed_style_costing_report()
    assert rep["ok"] is True
    row = next(r for r in rep["rows"] if r["Style"] == "1008")
    # 1 recorded hour × (480 / 8) = 60, not the piece value alone
    assert row["Internal_Stitching_Cost_Rs"] == 60.0
    assert row["Status"] == "Pending"

    upd = svc.update_completed_style_outsider("1008", outsider_cost_rs=20.0, outsider_vendor="Manoh patwa")
    assert upd["ok"] is True

    rep2 = svc.completed_style_costing_report()
    row2 = next(r for r in rep2["rows"] if r["Style"] == "1008")
    assert row2["Outsider_Cost_Rs"] == 20.0
    assert row2["Outsider_Vendor"] == "Manoh patwa"
    # Actual_Overall_Cost_Rs = internal stitching only (outsider is informational, not added)
    assert row2["Actual_Overall_Cost_Rs"] == 60.0

    fin = svc.finalize_completed_style_cost("1008", finalized_by="qa")
    assert fin["ok"] is True
    rep3 = svc.completed_style_costing_report()
    row3 = next(r for r in rep3["rows"] if r["Style"] == "1008")
    assert row3["Status"] == "Fully Costed"
    assert row3["Finalized_By"] == "qa"
    assert row3["Internal_Stitching_Cost_Rs"] == 60.0

    # Later hour rows must not change a finalized style cost.
    pl = get_sheet_df("production_log")
    extra = pl.iloc[0].to_dict()
    extra["H_09_10"] = 10
    extra["H_10_11"] = 12
    extra["Total_Pieces"] = 22
    extra["Piece_Value_Rs"] = 72.0
    extra["Save_Time"] = "2026-06-02 11:00:00"
    save_sheet_df("production_log", pd.concat([pl, pd.DataFrame([extra])], ignore_index=True))
    rep4 = svc.completed_style_costing_report()
    row4 = next(r for r in rep4["rows"] if r["Style"] == "1008")
    assert row4["Internal_Stitching_Cost_Rs"] == 60.0
    blocked = svc.save_production_entry(
        date_str="2026-06-03",
        karigar_id="K001",
        karigar_name="Ramesh",
        challan_no="CH-1008",
        style="1008",
        hour_entries=[{"hour_col": "H_09_10", "operation": "Stitching", "pieces": 8}],
    )
    assert blocked["ok"] is False


def test_style_costing_actual_labour_uses_recorded_hours_not_piece_rate():
    """Old rows with a high piece value must cost hours × hourly salary."""
    save_sheet_df(
        "karigar_master",
        pd.DataFrame([{"Karigar_ID": "K001", "Name": "Ramesh", "Skill": "Stitching", "Daily_Rate_Rs": 480}]),
    )
    save_sheet_df(
        "style_master",
        pd.DataFrame([{"Style": "STYLE-H", "Operation": "Stitch", "Target": 80, "Rate_Rs": 10}]),
    )
    save_sheet_df(
        "challan_master",
        pd.DataFrame(
            [
                {
                    "Challan_No": "CH-H",
                    "Style": "STYLE-H",
                    "Party": "P1",
                    "Total_Qty": 50,
                    "Received_Qty": 50,
                    "Rate_Per_Pc": 20,
                    "Deposit_Rs": 0,
                    "Date": "2026-05-15",
                }
            ]
        ),
    )
    save_sheet_df(
        "production_log",
        pd.DataFrame(
            [
                {
                    "Date": "2026-05-15",
                    "Style": "STYLE-H",
                    "Operation": "Stitch",
                    "Karigar_ID": "K001",
                    "Karigar_Name": "Ramesh",
                    "Challan_No": "CH-H",
                    "H_09_10": 20,
                    "H_10_11": 20,
                    "Total_Pieces": 40,
                    "Rate_Rs": 10,
                    "Piece_Value_Rs": 400,
                    "Daily_Rate_Rs": 480,
                }
            ]
        ),
    )
    rep = svc.style_costing_report(month="All", style="STYLE-H", party="All")
    row = next(r for r in rep["rows"] if r["Challan_No"] == "CH-H")
    # 2 hours × 60 = 120. Piece value 400 must not be used as actual labour.
    assert float(row["Actual_Labour_Rs"]) == 120.0
    assert float(row["Target_Labour_Rs"]) == 500.0
    assert float(row["PL_Rs"]) == 380.0


def test_dashboard_styles_running_today_and_last_assignment():
    save_sheet_df(
        "karigar_master",
        pd.DataFrame([{"Karigar_ID": "K001", "Name": "Ramesh", "Skill": "Stitching", "Daily_Rate_Rs": 480}]),
    )
    save_sheet_df(
        "style_master",
        pd.DataFrame([{"Style": "STYLE-T", "Operation": "Stitch", "Target": 80, "Rate_Rs": 5}]),
    )
    save_sheet_df(
        "challan_master",
        pd.DataFrame(
            [
                {
                    "Challan_No": "CH-T",
                    "Style": "STYLE-T",
                    "Party": "Buyer",
                    "Challan_Description": "Blue kurta",
                    "Total_Qty": 40,
                    "Received_Qty": 0,
                    "Rate_Per_Pc": 20,
                    "Date": "2026-05-15",
                }
            ]
        ),
    )
    saved = svc.save_production_entry(
        date_str="2026-05-15",
        karigar_id="K001",
        karigar_name="Ramesh",
        challan_no="CH-T",
        style="STYLE-T",
        hour_entries=[
            {"hour_col": "H_09_10", "operation": "Stitch", "pieces": 10},
            {"hour_col": "H_10_11", "operation": "Stitch", "pieces": 10},
        ],
    )
    assert saved["ok"] is True
    dash = svc.dashboard_summary("2026-05-15")
    running = dash["styles_running_today"]
    assert len(running) == 1
    assert running[0]["Style"] == "STYLE-T"
    assert running[0]["Hours"] == 2
    assert running[0]["Budget_Rs"] == 100.0
    assert running[0]["Actual_Labour_Rs"] == 120.0
    assert running[0]["Status"] == "Over budget"
    assert dash["metrics"]["actual_labour_today"] == 120.0

    last = svc.last_production_assignment("2026-05-15", "K001")
    assert last["found"] is True
    assert last["style"] == "STYLE-T"
    assert last["challan_no"] == "CH-T"
    assert last["party"] == "Buyer"
    assert "STYLE-T" in last["challan_description"]

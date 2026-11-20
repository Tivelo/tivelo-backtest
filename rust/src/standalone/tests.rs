use std::fs;
use std::sync::Arc;

use arrow_array::{BooleanArray, Date32Array, Float64Array, RecordBatch, StringArray};
use parquet::arrow::ArrowWriter;
use serde_json::{Value, json};

use super::{date_number, run};

#[test]
fn daily_parquet_pipeline_applies_fixed_factors_and_keeps_raw_fill_prices() {
    let path = std::env::temp_dir().join(format!("tivelo-backtest-price-{}", std::process::id()));
    fs::create_dir(&path).unwrap();
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(path.clone());
    let day = date_number("2026-01-05").unwrap();
    let batch = RecordBatch::try_from_iter([
        (
            "symbol",
            Arc::new(StringArray::from(vec!["000001.SZ"; 2])) as Arc<dyn arrow_array::Array>,
        ),
        ("date", Arc::new(Date32Array::from(vec![day, day + 1]))),
        ("open", Arc::new(Float64Array::from(vec![12.0, 6.0]))),
        ("high", Arc::new(Float64Array::from(vec![12.0, 6.0]))),
        ("low", Arc::new(Float64Array::from(vec![12.0, 6.0]))),
        ("close", Arc::new(Float64Array::from(vec![12.0, 6.0]))),
        (
            "cumulative_factor",
            Arc::new(Float64Array::from(vec![1.0, 2.0])),
        ),
        ("entry", Arc::new(BooleanArray::from(vec![true, false]))),
        ("exit", Arc::new(BooleanArray::from(vec![false, true]))),
    ])
    .unwrap();
    let file = fs::File::create(path.join("daily.parquet")).unwrap();
    let mut writer = ArrowWriter::try_new(file, batch.schema(), None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();

    let request_path = path.join("request.json");
    let mut request = json!({
        "data": "daily.parquet",
        "mode": "independent",
        "strategy": {"kind": "columns"},
        "matcher": {"fees_pct": 0.0, "slippage_bps": 0.0},
    });
    for (view, expected_return) in [
        (json!({"mode": "raw"}), -0.5),
        (json!({"mode": "qfq", "anchor": "2026-01-06"}), 0.0),
        (json!({"mode": "hfq", "anchor": "2026-01-05"}), 0.0),
    ] {
        request["price_view"] = view;
        fs::write(&request_path, serde_json::to_vec(&request).unwrap()).unwrap();
        let mut result = Vec::new();
        run(&request_path, &mut result).unwrap();
        let report: Value = serde_json::from_slice(&result).unwrap();
        assert_eq!(report["stats"]["n_trades"], 1);
        assert_eq!(report["trades"][0]["entry_price"], 12.0);
        assert_eq!(report["trades"][0]["exit_price"], 6.0);
        assert_eq!(report["trades"][0]["pnl_pct"], expected_return);
    }
    request["price_view"] = json!({"mode": "qfq", "anchor": "2026-01-07"});
    fs::write(&request_path, serde_json::to_vec(&request).unwrap()).unwrap();
    assert!(
        run(&request_path, Vec::new())
            .unwrap_err()
            .to_string()
            .contains("price anchor")
    );
}

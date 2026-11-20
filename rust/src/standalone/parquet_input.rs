use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs::{self, File};
use std::path::{Path, PathBuf};

use arrow_array::{
    Array, BooleanArray, Date32Array, Float32Array, Float64Array, Int8Array, Int16Array,
    Int32Array, Int64Array, LargeStringArray, RecordBatch, StringArray, StringViewArray,
    UInt8Array, UInt16Array, UInt32Array, UInt64Array,
};
use parquet::arrow::{ProjectionMask, arrow_reader::ParquetRecordBatchReaderBuilder};
use rayon::prelude::*;

use super::{PRICE_SCALE, Result, SessionRange, date_number};

pub(super) struct Fields {
    pub(super) required: BTreeSet<String>,
    pub(super) optional: HashMap<String, f64>,
}

#[derive(Default)]
pub(super) struct Panel {
    pub(super) days: Vec<i32>,
    pub(super) symbols: Vec<String>,
    pub(super) names: Vec<String>,
    pub(super) present: Vec<bool>,
    pub(super) columns: Vec<Vec<f64>>,
    lookup: HashMap<String, usize>,
}

impl Panel {
    pub(super) fn column_index(&self, name: &str) -> Option<usize> {
        self.lookup.get(name).copied()
    }

    pub(super) fn required_column(&self, name: &str) -> Result<usize> {
        self.column_index(name)
            .ok_or_else(|| format!("missing required Parquet column {name}").into())
    }
}

fn paths(path: &Path, range: &SessionRange) -> Result<Vec<PathBuf>> {
    if path.metadata()?.is_file() {
        return Ok(vec![path.to_owned()]);
    }
    let mut files = Vec::new();
    for directory in fs::read_dir(path)? {
        let directory = directory?;
        if !directory.file_type()?.is_dir() {
            continue;
        }
        let label = directory.file_name();
        let Some(day) = label.to_str().and_then(|name| name.strip_prefix("date=")) else {
            continue;
        };
        if !range.contains(date_number(day)?) {
            continue;
        }
        for entry in fs::read_dir(directory.path())? {
            let entry = entry?;
            if entry.path().extension().is_some_and(|ext| ext == "parquet")
                && entry.file_type()?.is_file()
            {
                files.push(entry.path());
            }
        }
    }
    files.sort_unstable();
    Ok(files)
}

fn read_file(path: &Path, fields: &Fields) -> Result<Vec<RecordBatch>> {
    let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?;
    for name in fields
        .required
        .iter()
        .map(String::as_str)
        .chain(["symbol", "date"])
    {
        if reader.schema().index_of(name).is_err() {
            return Err(format!("{} is missing required column {name}", path.display()).into());
        }
    }
    let leaves = reader
        .parquet_schema()
        .columns()
        .iter()
        .enumerate()
        .filter_map(|(index, column)| {
            let [name] = column.path().parts() else {
                return None;
            };
            (matches!(name.as_str(), "symbol" | "date" | "name")
                || fields.required.contains(name)
                || fields.optional.contains_key(name))
            .then_some(index)
        });
    let projection = ProjectionMask::leaves(reader.parquet_schema(), leaves);
    Ok(reader
        .with_projection(projection)
        .with_batch_size(16_384)
        .build()?
        .collect::<std::result::Result<_, _>>()?)
}

enum TextColumn<'a> {
    String(&'a StringArray),
    Large(&'a LargeStringArray),
    View(&'a StringViewArray),
}

impl<'a> TextColumn<'a> {
    fn new(array: &'a dyn Array) -> Result<Self> {
        if let Some(values) = array.as_any().downcast_ref::<StringArray>() {
            Ok(Self::String(values))
        } else if let Some(values) = array.as_any().downcast_ref::<LargeStringArray>() {
            Ok(Self::Large(values))
        } else if let Some(values) = array.as_any().downcast_ref::<StringViewArray>() {
            Ok(Self::View(values))
        } else {
            Err(format!("expected a string column, got {}", array.data_type()).into())
        }
    }

    fn value(&self, row: usize) -> Option<&'a str> {
        match self {
            Self::String(values) => values.is_valid(row).then(|| values.value(row)),
            Self::Large(values) => values.is_valid(row).then(|| values.value(row)),
            Self::View(values) => values.is_valid(row).then(|| values.value(row)),
        }
    }
}

struct Axes<'a> {
    days: &'a Date32Array,
    symbols: TextColumn<'a>,
}

impl<'a> Axes<'a> {
    fn new(batch: &'a RecordBatch) -> Result<Self> {
        let days = batch
            .column_by_name("date")
            .and_then(|array| array.as_any().downcast_ref::<Date32Array>())
            .ok_or("date must be a Parquet Date32 column")?;
        let symbols = batch
            .column_by_name("symbol")
            .ok_or("missing Parquet symbol column")?;
        Ok(Self {
            days,
            symbols: TextColumn::new(symbols.as_ref())?,
        })
    }

    fn selected(
        &self,
        row: usize,
        range: &SessionRange,
        selection: &HashSet<&str>,
    ) -> Result<Option<(i32, &'a str)>> {
        if self.days.is_null(row) {
            return Err("Parquet row has a null date".into());
        }
        let day = self.days.value(row);
        if !range.contains(day) {
            return Ok(None);
        }
        let symbol = self
            .symbols
            .value(row)
            .ok_or("Parquet row has a null symbol")?;
        Ok((selection.is_empty() || selection.contains(symbol)).then_some((day, symbol)))
    }
}

fn copy_numeric(
    name: &str,
    source: &dyn Array,
    rows: &[(usize, usize)],
    target: &mut [f64],
    null: f64,
) -> Result<()> {
    macro_rules! copy_as {
        ($($ty:ty),+ $(,)?) => {
            $(if let Some(values) = source.as_any().downcast_ref::<$ty>() {
                for &(row, cell) in rows {
                    target[cell] = if values.is_valid(row) { values.value(row) as f64 } else { null };
                }
                return Ok(());
            })+
        };
    }
    copy_as!(
        Float64Array,
        Float32Array,
        Int64Array,
        UInt64Array,
        Int32Array,
        UInt32Array,
        Int16Array,
        UInt16Array,
        Int8Array,
        UInt8Array,
    );
    if let Some(values) = source.as_any().downcast_ref::<BooleanArray>() {
        for &(row, cell) in rows {
            target[cell] = if values.is_valid(row) {
                f64::from(values.value(row))
            } else {
                null
            };
        }
        return Ok(());
    }
    Err(format!(
        "column {name} must be numeric or Boolean, got {}",
        source.data_type()
    )
    .into())
}

pub(super) fn read(
    path: &Path,
    range: &SessionRange,
    symbols: &[String],
    fields: &Fields,
) -> Result<Panel> {
    let files = paths(path, range)?;
    // An engine can also run alongside another application. Bound the default
    // number of readers instead of letting a machine-wide pool open every part.
    let available = std::thread::available_parallelism().map_or(1, usize::from);
    let threads = std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&count| count > 0)
        .unwrap_or(available)
        .min(8);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    let groups = pool.install(|| {
        files
            .par_iter()
            .map(|file| read_file(file, fields))
            .collect::<Result<Vec<_>>>()
    })?;
    let batches = groups.iter().flatten().collect::<Vec<_>>();
    let axes: Vec<_> = batches
        .iter()
        .map(|batch| Axes::new(batch))
        .collect::<Result<_>>()?;
    let selection: HashSet<_> = symbols.iter().map(String::as_str).collect();
    let mut days = BTreeSet::new();
    let mut observed = HashSet::new();
    for axis in &axes {
        for row in 0..axis.days.len() {
            if let Some((day, symbol)) = axis.selected(row, range, &selection)? {
                days.insert(day);
                observed.insert(symbol);
            }
        }
    }
    if observed.is_empty() {
        return Ok(Panel::default());
    }
    let days: Vec<_> = days.into_iter().collect();
    let mut assets: Vec<_> = observed.into_iter().collect();
    assets.sort_unstable();
    let day_index: HashMap<_, _> = days.iter().copied().zip(0..).collect();
    let asset_index: HashMap<_, _> = assets.iter().copied().zip(0..).collect();
    let size = days
        .len()
        .checked_mul(assets.len())
        .ok_or("daily panel dimensions overflow")?;
    let mut column_names = fields.required.clone();
    for name in fields.optional.keys() {
        if name != PRICE_SCALE
            || batches
                .iter()
                .any(|batch| batch.column_by_name(name).is_some())
        {
            column_names.insert(name.clone());
        }
    }
    let mut panel = Panel {
        days,
        symbols: assets.iter().map(|symbol| (*symbol).to_owned()).collect(),
        names: vec![String::new(); assets.len()],
        ..Panel::default()
    };
    panel.present.try_reserve_exact(size)?;
    panel.present.resize(size, false);
    for name in &column_names {
        let mut column = Vec::new();
        column.try_reserve_exact(size)?;
        column.resize(size, f64::NAN);
        panel.lookup.insert(name.clone(), panel.columns.len());
        panel.columns.push(column);
    }
    for (batch, axis) in batches.into_iter().zip(axes) {
        let names = batch
            .column_by_name("name")
            .map(|array| TextColumn::new(array.as_ref()))
            .transpose()?;
        let mut rows = Vec::with_capacity(batch.num_rows());
        for row in 0..batch.num_rows() {
            let Some((day, symbol)) = axis.selected(row, range, &selection)? else {
                continue;
            };
            let asset = asset_index[symbol];
            let cell = day_index[&day] * assets.len() + asset;
            if std::mem::replace(&mut panel.present[cell], true) {
                return Err(format!(
                    "duplicate Parquet row for {symbol} on {}",
                    super::date_label(day)?
                )
                .into());
            }
            if panel.names[asset].is_empty()
                && let Some(name) = names.as_ref().and_then(|names| names.value(row))
            {
                panel.names[asset] = name.to_owned();
            }
            rows.push((row, cell));
        }
        for (name, target) in column_names.iter().zip(&mut panel.columns) {
            if let Some(column) = batch.column_by_name(name) {
                // Legacy matrices treat missing volume on a known bar as zero,
                // but assume a positive volume for datasets with no such field.
                let null = if name == "volume" || name.starts_with("signal_limit_") {
                    0.0
                } else {
                    f64::NAN
                };
                copy_numeric(name, column.as_ref(), &rows, target, null)?;
            } else {
                let default = fields
                    .optional
                    .get(name)
                    .ok_or_else(|| format!("missing numeric column {name}"))?;
                for &(_, cell) in &rows {
                    target[cell] = *default;
                }
            }
        }
    }
    Ok(panel)
}

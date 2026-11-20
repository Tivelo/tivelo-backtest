//! Exact cash and settled inventory for the strict daily and continuous engines.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use num_bigint::{BigInt, Sign};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

#[derive(Clone, Default)]
pub(crate) struct Exact {
    coefficient: BigInt,
    scale: u32,
}

impl Exact {
    pub(crate) fn parse(value: &str) -> PyResult<Self> {
        let invalid = || PyValueError::new_err("invalid exact decimal");
        let (mantissa, exponent) = match value.split_once(['e', 'E']) {
            Some((a, b)) => (a, b.parse::<i32>().map_err(|_| invalid())?),
            None => (value, 0),
        };
        let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
        // Contract values fit decimal128. The same parser accepts exact
        // intermediates and exponent notation from decimal.Decimal.
        if mantissa.len() > 100 || !(-100..=100).contains(&exponent) {
            return Err(invalid());
        }
        let digits = format!("{whole}{fraction}");
        let mut coefficient = BigInt::parse_bytes(digits.as_bytes(), 10).ok_or_else(invalid)?;
        let scale = fraction.len() as i32 - exponent;
        if scale < 0 {
            coefficient *= Self::power((-scale) as u32);
        }
        Ok(Self {
            coefficient,
            scale: scale.max(0) as u32,
        })
    }

    fn power(scale: u32) -> BigInt {
        BigInt::from(10u8).pow(scale)
    }

    fn at_scale(&self, scale: u32) -> BigInt {
        if scale == self.scale {
            self.coefficient.clone()
        } else {
            &self.coefficient * Self::power(scale - self.scale)
        }
    }

    pub(crate) fn add(&self, other: &Self) -> Self {
        let scale = self.scale.max(other.scale);
        Self {
            coefficient: self.at_scale(scale) + other.at_scale(scale),
            scale,
        }
    }

    pub(crate) fn subtract(&self, other: &Self) -> Self {
        let scale = self.scale.max(other.scale);
        Self {
            coefficient: self.at_scale(scale) - other.at_scale(scale),
            scale,
        }
    }

    pub(crate) fn multiply(&self, other: &Self) -> Self {
        Self {
            coefficient: &self.coefficient * &other.coefficient,
            scale: self.scale + other.scale,
        }
    }

    fn negate(&self) -> Self {
        Self {
            coefficient: -&self.coefficient,
            scale: self.scale,
        }
    }

    pub(crate) fn cmp(&self, other: &Self) -> Ordering {
        if self.scale == other.scale {
            self.coefficient.cmp(&other.coefficient)
        } else {
            let scale = self.scale.max(other.scale);
            self.at_scale(scale).cmp(&other.at_scale(scale))
        }
    }

    pub(crate) fn is_zero(&self) -> bool {
        self.coefficient.sign() == Sign::NoSign
    }

    pub(crate) fn is_positive(&self) -> bool {
        self.coefficient.sign() == Sign::Plus
    }

    pub(crate) fn is_multiple_of(&self, step: &Self) -> bool {
        let (numerator, divisor) = self.ratio_parts(step, 0);
        divisor.sign() != Sign::NoSign && (numerator % divisor).sign() == Sign::NoSign
    }

    fn is_integer(&self) -> bool {
        self.scale == 0 || (&self.coefficient % Self::power(self.scale)).sign() == Sign::NoSign
    }

    pub(crate) fn text(&self) -> String {
        if self.scale == 0 {
            self.coefficient.to_string()
        } else {
            format!("{}e-{}", self.coefficient, self.scale)
        }
    }

    fn ratio_parts(&self, denominator: &Self, digits: u32) -> (BigInt, BigInt) {
        let left = self.scale;
        let right = denominator.scale + digits;
        let scale = left.max(right);
        (
            self.at_scale(scale),
            &denominator.coefficient * Self::power(scale - right),
        )
    }

    fn divide_half_even(&self, denominator: &Self, scale: u32) -> Self {
        // Lots, their costs, and remaining units are nonnegative.
        let (numerator, divisor) = self.ratio_parts(denominator, scale);
        let mut quotient = &numerator / &divisor;
        let twice = (&numerator % &divisor) * 2u8;
        if twice > divisor || (twice == divisor && (&quotient % 2u8).sign() != Sign::NoSign) {
            quotient += 1u8;
        }
        Self {
            coefficient: quotient,
            scale,
        }
    }
}

#[derive(Clone)]
struct Lot {
    quantity: Exact,
    cost: Exact,
    sellable_at: i64,
}

type Position = (String, String, String, String);

#[pyclass(module = "tivelo_backtest._rust_match")]
pub(crate) struct Inventory {
    cash: Exact,
    lots: BTreeMap<String, Vec<Lot>>,
    generation: u64,
}

#[pyclass(module = "tivelo_backtest._rust_match")]
pub(crate) struct InventoryUpdate {
    key: String,
    generation: u64,
    cash: Exact,
    lots: Vec<Lot>,
    cash_delta: Exact,
    quantity_delta: Exact,
}

#[pymethods]
impl InventoryUpdate {
    #[getter]
    fn cash(&self) -> String {
        self.cash.text()
    }

    #[getter]
    fn cash_delta(&self) -> String {
        self.cash_delta.text()
    }

    #[getter]
    fn quantity_delta(&self) -> String {
        self.quantity_delta.text()
    }
}

#[pyclass(module = "tivelo_backtest._rust_match")]
pub(crate) struct InventoryCheckpoint {
    key: String,
    cash: Exact,
    lots: Option<Vec<Lot>>,
}

#[pymethods]
impl Inventory {
    #[new]
    fn new(cash: &str) -> PyResult<Self> {
        Ok(Self {
            cash: Exact::parse(cash)?,
            lots: BTreeMap::new(),
            generation: 0,
        })
    }

    #[getter]
    fn cash(&self) -> String {
        self.cash.text()
    }

    #[setter]
    fn set_cash(&mut self, value: &str) -> PyResult<()> {
        self.cash = Exact::parse(value)?;
        self.generation += 1;
        Ok(())
    }

    #[pyo3(signature = (key, at=None))]
    fn quantity(&self, key: &str, at: Option<i64>) -> String {
        self.for_asset(key)
            .iter()
            .filter(|lot| at.is_none_or(|time| lot.sellable_at <= time))
            .fold(Exact::default(), |total, lot| total.add(&lot.quantity))
            .text()
    }

    fn positions(&self, at: i64) -> Vec<Position> {
        self.lots
            .iter()
            .filter(|(_, lots)| !lots.is_empty())
            .map(|(key, lots)| {
                let (mut quantity, mut available, mut cost) =
                    (Exact::default(), Exact::default(), Exact::default());
                for lot in lots {
                    quantity = quantity.add(&lot.quantity);
                    cost = cost.add(&lot.cost);
                    if lot.sellable_at <= at {
                        available = available.add(&lot.quantity);
                    }
                }
                (key.clone(), quantity.text(), available.text(), cost.text())
            })
            .collect()
    }

    fn checkpoint(&self, key: String) -> InventoryCheckpoint {
        let lots = self.lots.get(&key).cloned();
        InventoryCheckpoint {
            key,
            cash: self.cash.clone(),
            lots,
        }
    }

    fn restore(&mut self, checkpoint: &InventoryCheckpoint) {
        self.cash = checkpoint.cash.clone();
        if let Some(lots) = &checkpoint.lots {
            self.lots.insert(checkpoint.key.clone(), lots.clone());
        } else {
            self.lots.remove(&checkpoint.key);
        }
        self.generation += 1;
    }

    #[pyo3(signature = (key, price, quantity, fees, filled_at, unlock=None))]
    fn prepare_fill(
        &self,
        key: String,
        price: &str,
        quantity: &str,
        fees: &str,
        filled_at: i64,
        unlock: Option<i64>,
    ) -> PyResult<Option<InventoryUpdate>> {
        let price = Exact::parse(price)?;
        let quantity = Exact::parse(quantity)?;
        let fees = Exact::parse(fees)?;
        let notional = price.multiply(&quantity);
        let mut lots = self.for_asset(&key).to_vec();
        let (cash_delta, quantity_delta) = if let Some(sellable_at) = unlock {
            let debit = notional.add(&fees);
            lots.push(Lot {
                quantity: quantity.clone(),
                cost: debit.clone(),
                sellable_at,
            });
            (debit.negate(), quantity)
        } else {
            let mut remaining = quantity.clone();
            let mut revised = Vec::with_capacity(lots.len());
            for mut lot in lots {
                if lot.sellable_at <= filled_at && !remaining.is_zero() {
                    let sold = if lot.quantity.cmp(&remaining) == Ordering::Greater {
                        &remaining
                    } else {
                        &lot.quantity
                    };
                    let left = lot.quantity.subtract(sold);
                    remaining = remaining.subtract(sold);
                    if left.is_zero() {
                        continue;
                    }
                    lot.cost = lot.cost.multiply(&left).divide_half_even(&lot.quantity, 12);
                    lot.quantity = left;
                }
                revised.push(lot);
            }
            if !remaining.is_zero() {
                return Ok(None);
            }
            lots = revised;
            (notional.subtract(&fees), quantity.negate())
        };
        let cash = self.cash.add(&cash_delta);
        Ok(Some(InventoryUpdate {
            key,
            generation: self.generation,
            cash,
            lots,
            cash_delta,
            quantity_delta,
        }))
    }

    fn prepare_split(&self, key: String, ratio: &str) -> PyResult<Option<InventoryUpdate>> {
        let ratio = Exact::parse(ratio)?;
        let mut lots = self.for_asset(&key).to_vec();
        let mut added = Exact::default();
        for lot in &mut lots {
            let revised = lot.quantity.multiply(&ratio);
            if !revised.is_integer() {
                return Ok(None);
            }
            // The strict position contract rejects more than 26 integral digits.
            let limit = Exact {
                coefficient: Exact::power(26),
                scale: 0,
            };
            if revised.cmp(&limit) != Ordering::Less {
                return Err(PyValueError::new_err("split quantity exceeds decimal128"));
            }
            added = added.add(&revised.subtract(&lot.quantity));
            lot.quantity = revised;
        }
        Ok(Some(InventoryUpdate {
            key,
            generation: self.generation,
            cash: self.cash.clone(),
            lots,
            cash_delta: Exact::default(),
            quantity_delta: added,
        }))
    }

    fn commit(&mut self, update: &InventoryUpdate) -> PyResult<()> {
        if self.generation != update.generation {
            return Err(PyRuntimeError::new_err(
                "inventory changed before applying update",
            ));
        }
        self.cash = update.cash.clone();
        self.lots.insert(update.key.clone(), update.lots.clone());
        self.generation += 1;
        Ok(())
    }

    fn mark(&self, receivable: &str, prices: Vec<(String, String)>) -> PyResult<String> {
        let mut equity = self.cash.add(&Exact::parse(receivable)?);
        for (key, price) in prices {
            let quantity = self
                .for_asset(&key)
                .iter()
                .fold(Exact::default(), |total, lot| total.add(&lot.quantity));
            equity = equity.add(&quantity.multiply(&Exact::parse(&price)?));
        }
        Ok(equity.text())
    }
}

impl Inventory {
    fn for_asset(&self, key: &str) -> &[Lot] {
        self.lots.get(key).map_or(&[], Vec::as_slice)
    }
}

pub(crate) fn opening_price(
    quote: &Exact,
    tick: &Exact,
    slippage: &Exact,
    buy: bool,
) -> PyResult<Exact> {
    let basis = Exact {
        coefficient: BigInt::from(10_000u32),
        scale: 0,
    };
    let factor = if buy {
        basis.add(slippage)
    } else {
        basis.subtract(slippage)
    };
    let (numerator, divisor) = quote
        .multiply(&factor)
        .ratio_parts(&tick.multiply(&basis), 0);
    if divisor.sign() != Sign::Plus {
        return Err(PyValueError::new_err("invalid price tick"));
    }
    let mut units = &numerator / &divisor;
    if buy && (&numerator % &divisor).sign() == Sign::Plus {
        units += 1u8;
    }
    Ok(tick.multiply(&Exact {
        coefficient: units,
        scale: 0,
    }))
}

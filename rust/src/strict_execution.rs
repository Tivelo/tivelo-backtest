//! Strict daily and continuous matching, using the injected market rules.

use std::cmp::Ordering;

use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::ledger::{Exact, opening_price};

struct Contracts<'py> {
    decimal: Bound<'py, PyAny>,
    error: Bound<'py, PyAny>,
    error_codes: Bound<'py, PyAny>,
    positive: Bound<'py, PyAny>,
    bind_order: Bound<'py, PyAny>,
}

impl<'py> Contracts<'py> {
    fn load(py: Python<'py>) -> PyResult<Self> {
        let account = py.import("tivelo_backtest.account")?;
        Ok(Self {
            decimal: account.getattr("Decimal")?,
            error: account.getattr("TiveloError")?,
            error_codes: account.getattr("ErrorCode")?,
            positive: account.getattr("_POSITIVE")?,
            bind_order: account.getattr("bind_order_rules")?,
        })
    }

    fn decimal(&self, value: &Exact) -> PyResult<Bound<'py, PyAny>> {
        self.decimal.call1((value.text(),))
    }

    fn error(&self, code: &str, description: &str) -> PyErr {
        match self
            .error_codes
            .getattr(code)
            .and_then(|error| self.error.call1((error, description)))
        {
            Ok(exception) => PyErr::from_value(exception),
            Err(error) => error,
        }
    }
}

fn exact(value: &Bound<'_, PyAny>) -> PyResult<Exact> {
    Exact::parse(value.str()?.to_str()?)
}

fn blocked(
    account: &Bound<'_, PyAny>,
    order: &Bound<'_, PyAny>,
    at: &Bound<'_, PyAny>,
    reason: &str,
) -> PyResult<()> {
    account.call_method1("_blocked", (order, at, reason))?;
    Ok(())
}

type OpeningFacts<'py> = (Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>);

#[pyfunction]
pub(crate) fn match_openings<'py>(
    account: &Bound<'py, PyAny>,
    orders: &Bound<'py, PyAny>,
    at: &Bound<'py, PyAny>,
    facts: OpeningFacts<'py>,
    rules: &Bound<'py, PyAny>,
    slippage: &str,
) -> PyResult<()> {
    let py = account.py();
    let contracts = Contracts::load(py)?;
    let (instruments, prices, references) = facts;
    let currency = account.getattr("currency")?;
    let next_session = account.getattr("order_expiry")?.extract::<String>()? == "next_session";
    let slippage = Exact::parse(slippage)?;
    let kw_at = PyDict::new(py);
    kw_at.set_item("at", at)?;
    let bind_args = PyDict::new(py);
    bind_args.set_item("at", at)?;
    let size_args = PyDict::new(py);

    for result in orders.try_iter()? {
        let order = result?;
        let eligible = order.getattr("eligible_at")?;
        if at.lt(&eligible)? {
            continue;
        }
        if next_session && at.gt(&eligible)? {
            blocked(account, &order, at, "missed_eligible_open")?;
            continue;
        }
        let signal = order.getattr("signal")?;
        let key = signal.getattr("instrument_id")?;
        let security = instruments.call_method1("get", (&key,))?;
        if security.is_none() {
            return Err(contracts.error(
                "DATA_COVERAGE_INSUFFICIENT",
                "Historical instrument state is missing",
            ));
        }
        let class = security.getattr("asset_class")?.extract::<String>()?;
        if !security.getattr("instrument_id")?.eq(&key)?
            || !matches!(class.as_str(), "equity" | "fund")
        {
            return Err(contracts.error(
                "UNSUPPORTED_ASSET",
                "Cash equity account cannot execute this instrument",
            ));
        }
        if !security.getattr("quote_currency")?.eq(&currency)?
            || !security.getattr("settlement_currency")?.eq(&currency)?
        {
            return Err(contracts.error(
                "UNSUPPORTED_CAPABILITY",
                "Multi-currency settlement needs another account model",
            ));
        }
        let expires = security.getattr("valid_to")?;
        if security.getattr("available_at")?.gt(at)?
            || security.getattr("valid_from")?.gt(at)?
            || (!expires.is_none() && at.ge(&expires)?)
        {
            return Err(contracts.error(
                "FUTURE_INFORMATION",
                "Instrument state is not known/effective",
            ));
        }
        if !security.getattr("tradable")?.is_truthy()? {
            blocked(account, &order, at, "not_tradable")?;
            continue;
        }
        if !rules
            .call_method("is_open", (&security,), Some(&kw_at))?
            .is_truthy()?
        {
            blocked(account, &order, at, "outside_trading_session")?;
            continue;
        }
        if !prices.contains(&key)? {
            blocked(account, &order, at, "no_opening_quote")?;
            continue;
        }
        let quote = exact(
            &contracts
                .positive
                .call_method1("validate_python", (prices.get_item(&key)?,))?,
        )?;
        let terms = rules.call_method("trading_terms", (&security,), Some(&kw_at))?;
        bind_args.set_item("trading_terms", &terms)?;
        let sizing = contracts.bind_order.call(
            (rules, &security, signal.getattr("order_type")?),
            Some(&bind_args),
        )?;
        if sizing.is_none() {
            blocked(account, &order, at, "unsupported_order_type")?;
            continue;
        }
        let tick = exact(&terms.getattr("price_tick")?)?;
        if !quote.is_multiple_of(&tick) {
            return Err(contracts.error(
                "CONTRACT_INVALID",
                "Raw execution price violates the market tick",
            ));
        }
        let limit = order.getattr("raw_limit")?;
        let limit = (!limit.is_none()).then(|| exact(&limit)).transpose()?;
        if limit
            .as_ref()
            .is_some_and(|price| !price.is_multiple_of(&tick))
        {
            blocked(account, &order, at, "invalid_limit_tick")?;
            continue;
        }
        let bounds = rules.call_method(
            "price_bounds",
            (&security, references.call_method1("get", (&key,))?),
            Some(&kw_at),
        )?;
        let side = signal.getattr("side")?;
        let buy = side.extract::<String>()? == "buy";
        let price = opening_price(&quote, &tick, &slippage, buy)?;
        if !price.is_positive() {
            return Err(contracts.error(
                "CONTRACT_INVALID",
                "Slippage produces a nonpositive execution price",
            ));
        }
        if bounds.getattr("state")?.extract::<String>()? == "limited" {
            let lower = exact(&bounds.getattr("lower")?)?;
            let upper = exact(&bounds.getattr("upper")?)?;
            let outside = |value: &Exact| value.cmp(&lower).is_lt() || value.cmp(&upper).is_gt();
            if outside(&quote) {
                return Err(contracts.error(
                    "CONTRACT_INVALID",
                    "Raw execution price lies outside exchange bounds",
                ));
            }
            if limit.as_ref().is_some_and(outside) {
                blocked(account, &order, at, "limit_price_out_of_bounds")?;
                continue;
            }
            if (buy && price.cmp(&upper).is_ge()) || (!buy && price.cmp(&lower).is_le()) {
                blocked(
                    account,
                    &order,
                    at,
                    if buy { "limit_up" } else { "limit_down" },
                )?;
                continue;
            }
        }
        if limit.as_ref().is_some_and(|limit| {
            let order = price.cmp(limit);
            if buy { order.is_gt() } else { order.is_lt() }
        }) {
            blocked(account, &order, at, "limit_price_not_met")?;
            continue;
        }
        let available = account.call_method1("_quantity", (&key, at))?;
        if buy {
            size_args.set_item("available", py.None())?;
        } else {
            size_args.set_item("available", &available)?;
        }
        let quantity = order.getattr("quantity")?;
        let legal = sizing.call_method("quantity", (&side, &quantity), Some(&size_args))?;
        if !legal.eq(&quantity)? {
            let reason = if !buy && quantity.gt(&available)? {
                "insufficient_sellable_quantity"
            } else {
                "invalid_quantity"
            };
            blocked(account, &order, at, reason)?;
            continue;
        }
        let price_python = contracts.decimal(&price)?;
        let fees = rules.call_method(
            "fee_breakdown",
            (&security, &side, &quantity, &price_python),
            Some(&kw_at),
        )?;
        let notional = price.multiply(&exact(&quantity)?);
        if !fees.getattr("currency")?.eq(&currency)?
            || exact(&fees.getattr("notional")?)?.cmp(&notional) != Ordering::Equal
        {
            return Err(contracts.error(
                "CONTRACT_INVALID",
                "Fee quote uses another currency or notional",
            ));
        }
        let fee = exact(&fees.getattr("total")?)?;
        let debit = if buy {
            notional.add(&fee)
        } else {
            fee.subtract(&notional)
        };
        if debit.cmp(&exact(&account.getattr("_cash")?)?).is_gt() {
            blocked(account, &order, at, "insufficient_cash")?;
            continue;
        }
        account.call_method1(
            "_fill",
            (&order, &security, &price_python, &fees, at, rules),
        )?;
    }
    Ok(())
}

#[pyfunction]
pub(crate) fn match_continuous_orders<'py>(
    admission: &Bound<'py, PyAny>,
    orders: &Bound<'py, PyAny>,
    instrument: &Bound<'py, PyAny>,
    trade: &Bound<'py, PyAny>,
    confirmed_at: &Bound<'py, PyAny>,
    available: &Bound<'py, PyAny>,
    funding: (bool, &str),
) -> PyResult<()> {
    let py = admission.py();
    let account = admission.getattr("_account")?;
    let contracts = Contracts::load(py)?;
    let rules = admission.getattr("_rules")?;
    let at = trade.getattr("event_at")?;
    let buy = trade.getattr("aggressor_side")?.extract::<String>()? == "sell";
    let side = if buy { "buy" } else { "sell" };
    let mut liquidity = exact(&trade.getattr("quantity")?)?;
    let mut free = exact(available)?;
    let later_buy_reserve = Exact::parse(funding.1)?;
    let args = PyDict::new(py);
    args.set_item("filled_at", &at)?;

    for result in orders.try_iter()? {
        let order = result?;
        let price = order.getattr("raw_limit")?;
        let remaining = exact(&order.getattr("remaining_quantity")?)?;
        let quantity = if liquidity.cmp(&remaining).is_lt() {
            &liquidity
        } else {
            &remaining
        };
        let quantity_python = contracts.decimal(quantity)?;
        let fees =
            admission.call_method1("_fee", (instrument, side, &quantity_python, &price, &at))?;
        let reserve = if buy {
            let remainder = remaining.subtract(quantity);
            if remainder.is_zero() {
                Exact::default()
            } else {
                let fee = admission.call_method1(
                    "_fee",
                    (
                        instrument,
                        side,
                        contracts.decimal(&remainder)?,
                        &price,
                        &at,
                    ),
                )?;
                remainder
                    .multiply(&exact(&price)?)
                    .add(&exact(&fee.getattr("total")?)?)
            }
        } else {
            Exact::default()
        };
        let notional = exact(&fees.getattr("notional")?)?;
        let fee = exact(&fees.getattr("total")?)?;
        let debit = if buy {
            fee.add(&notional)
        } else {
            fee.subtract(&notional)
        };
        let held = exact(&order.getattr("reserved_cash")?)?;
        let room = free.add(&held);
        let required = debit.add(&reserve);
        if funding.0 && required.cmp(&held).is_gt() {
            return Err(contracts.error(
                "DATA_CONFLICT",
                "Trade needs additional cash after a later account event",
            ));
        }
        if required.cmp(&room).is_gt() {
            if required.cmp(&room.add(&later_buy_reserve)).is_le() {
                return Err(
                    contracts.error("DATA_CONFLICT", "Trade cash was reserved after execution")
                );
            }
            break;
        }
        args.set_item("quantity", &quantity_python)?;
        args.set_item("remaining_reserve", contracts.decimal(&reserve)?)?;
        account.call_method(
            "_fill",
            (&order, instrument, &price, &fees, confirmed_at, &rules),
            Some(&args),
        )?;
        let balance = room.subtract(&debit).subtract(&reserve);
        let change = balance.cmp(&free);
        if !change.is_eq() {
            account.call_method1(
                "_record_funding_change",
                (if change.is_gt() { confirmed_at } else { &at },),
            )?;
        }
        free = balance;
        liquidity = liquidity.subtract(quantity);
        if liquidity.is_zero() {
            break;
        }
    }
    Ok(())
}

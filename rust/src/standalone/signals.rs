use std::collections::{BTreeSet, HashMap};

use serde::Deserialize;

use super::{Result, parquet_input::Panel};

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum Strategy {
    Columns,
    Conditions {
        entry: Vec<Condition>,
        exit: Vec<Condition>,
        #[serde(default)]
        score: Option<String>,
    },
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct Condition {
    left: String,
    op: Operator,
    right: Right,
    #[serde(default)]
    left_days: usize,
    #[serde(default)]
    right_days: usize,
}

#[derive(Deserialize)]
enum Operator {
    #[serde(rename = ">")]
    Greater,
    #[serde(rename = ">=")]
    AtLeast,
    #[serde(rename = "<")]
    Less,
    #[serde(rename = "<=")]
    AtMost,
    #[serde(rename = "==")]
    Equal,
    #[serde(rename = "!=")]
    NotEqual,
}

impl Operator {
    fn test(&self, left: f64, right: f64) -> bool {
        left.is_finite()
            && right.is_finite()
            && match self {
                Self::Greater => left > right,
                Self::AtLeast => left >= right,
                Self::Less => left < right,
                Self::AtMost => left <= right,
                Self::Equal => left == right,
                Self::NotEqual => left != right,
            }
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Right {
    Number(f64),
    Text(String),
}

enum Operand<'a> {
    Literal(f64),
    Column(&'a str),
}

impl Right {
    fn operand(&self) -> Operand<'_> {
        match self {
            Self::Number(value) => Operand::Literal(*value),
            Self::Text(value) => match value.parse::<f64>() {
                Ok(number) => Operand::Literal(number),
                Err(_) => Operand::Column(value.strip_prefix("field:").unwrap_or(value)),
            },
        }
    }
}

struct Rule<'a> {
    left: usize,
    left_shift: usize,
    operator: &'a Operator,
    right: ResultOperand,
}

enum ResultOperand {
    Literal(f64),
    Column(usize, usize),
}

impl Condition {
    fn compile(&self, panel: &Panel) -> Result<Rule<'_>> {
        let right = match self.right.operand() {
            Operand::Literal(value) => ResultOperand::Literal(value),
            Operand::Column(name) => {
                ResultOperand::Column(panel.required_column(name)?, self.right_days)
            }
        };
        Ok(Rule {
            left: panel.required_column(&self.left)?,
            left_shift: self.left_days,
            operator: &self.op,
            right,
        })
    }
}

impl Rule<'_> {
    fn accepts(&self, panel: &Panel, history: &[usize]) -> bool {
        let value = |column: usize, shift| {
            history
                .iter()
                .rev()
                .nth(shift)
                .map_or(f64::NAN, |&cell| panel.columns[column][cell])
        };
        let left = value(self.left, self.left_shift);
        let right = match self.right {
            ResultOperand::Literal(number) => number,
            ResultOperand::Column(column, shift) => value(column, shift),
        };
        self.operator.test(left, right)
    }
}

pub(super) struct Signals {
    pub(super) entry: Vec<u8>,
    pub(super) exit: Vec<u8>,
    pub(super) score: Vec<f32>,
}

impl Strategy {
    pub(super) fn fields(
        &self,
        required: &mut BTreeSet<String>,
        optional: &mut HashMap<String, f64>,
    ) -> Result<()> {
        match self {
            Self::Columns => {
                required.extend(["entry".to_owned(), "exit".to_owned()]);
                optional.insert("score".into(), 0.0);
            }
            Self::Conditions { entry, exit, score } => {
                if entry.len() > 8 || exit.len() > 8 {
                    return Err("each side accepts at most eight daily conditions".into());
                }
                for rule in entry.iter().chain(exit) {
                    if rule.left_days > 60 || rule.right_days > 60 {
                        return Err("condition offsets must be within 0..60".into());
                    }
                    required.insert(rule.left.clone());
                    match rule.right.operand() {
                        Operand::Column(name) => {
                            required.insert(name.to_owned());
                        }
                        Operand::Literal(number) if !number.is_finite() => {
                            return Err("signal constants must be finite".into());
                        }
                        Operand::Literal(_) => {}
                    }
                }
                if let Some(column) = score {
                    required.insert(column.clone());
                }
            }
        }
        Ok(())
    }

    pub(super) fn evaluate(&self, panel: &Panel) -> Result<Signals> {
        let size = panel.present.len();
        let mut signals = Signals {
            entry: vec![0; size],
            exit: vec![0; size],
            score: vec![0.0; size],
        };
        let convert_score = |value: f64| {
            let score = value as f32;
            if score.is_finite() { score } else { 0.0 }
        };
        match self {
            Self::Columns => {
                for (name, target) in [("entry", &mut signals.entry), ("exit", &mut signals.exit)] {
                    let column = panel.required_column(name)?;
                    for (&value, flag) in panel.columns[column].iter().zip(target) {
                        *flag = u8::from(value.is_finite() && value != 0.0);
                    }
                }
                let score = panel.required_column("score")?;
                for (&value, score) in panel.columns[score].iter().zip(&mut signals.score) {
                    *score = convert_score(value);
                }
            }
            Self::Conditions { entry, exit, score } => {
                let entry = entry
                    .iter()
                    .map(|rule| rule.compile(panel))
                    .collect::<Result<Vec<_>>>()?;
                let exit = exit
                    .iter()
                    .map(|rule| rule.compile(panel))
                    .collect::<Result<Vec<_>>>()?;
                let score = score
                    .as_deref()
                    .map(|name| panel.required_column(name))
                    .transpose()?;
                let mut days = Vec::with_capacity(panel.days.len());
                for asset in 0..panel.symbols.len() {
                    days.clear();
                    for day in 0..panel.days.len() {
                        let cell = day * panel.symbols.len() + asset;
                        if !panel.present[cell] {
                            continue;
                        }
                        days.push(cell);
                        signals.entry[cell] = u8::from(
                            !entry.is_empty()
                                && entry.iter().all(|rule| rule.accepts(panel, &days)),
                        );
                        signals.exit[cell] = u8::from(
                            !exit.is_empty() && exit.iter().all(|rule| rule.accepts(panel, &days)),
                        );
                        if let Some(column) = score {
                            signals.score[cell] = convert_score(panel.columns[column][cell]);
                        }
                    }
                }
            }
        }
        Ok(signals)
    }
}

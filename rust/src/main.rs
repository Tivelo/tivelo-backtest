use std::io::{BufWriter, Write};
use std::path::PathBuf;

fn main() -> std::process::ExitCode {
    let mut args = std::env::args_os().skip(1);
    let Some(request) = args.next().map(PathBuf::from) else {
        eprintln!("usage: tivelo-backtest <request.json>");
        return std::process::ExitCode::from(2);
    };
    if args.next().is_some() {
        eprintln!("usage: tivelo-backtest <request.json>");
        return std::process::ExitCode::from(2);
    }
    let mut output = BufWriter::new(std::io::stdout().lock());
    match _rust_match::standalone::run(&request, &mut output) {
        Ok(()) => match output.flush() {
            Ok(()) => std::process::ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("{error}");
                std::process::ExitCode::FAILURE
            }
        },
        Err(error) => {
            eprintln!("{error}");
            std::process::ExitCode::FAILURE
        }
    }
}

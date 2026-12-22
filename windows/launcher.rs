// The console belongs to the calculator. Closing it stops the local server.
use std::{env, io, net::TcpListener, process::Command};

fn main() -> io::Result<()> {
    let root = env::current_exe()?.parent().unwrap().to_owned();
    let script = if env::args().nth(1).as_deref() == Some("--prdf") {
        "prdf_app.py"
    } else {
        "app.py"
    };
    let port = TcpListener::bind(("127.0.0.1", 0))?.local_addr()?.port();
    println!("Starting XRDlicious. Close this window to stop the calculator.");
    let status = Command::new(root.join("runtime/python.exe"))
        .current_dir(root.join("calculator"))
        .args(["-I", "-B", "-m", "streamlit", "run", script])
        .arg(format!("--server.port={port}"))
        .args([
            "--server.address=127.0.0.1",
            "--browser.serverAddress=127.0.0.1",
            "--server.headless=false",
            "--server.fileWatcherType=none",
            "--browser.gatherUsageStats=false",
        ])
        .status()?;
    if !status.success() {
        eprintln!("Calculator stopped ({status}). Press Enter to close.");
        io::stdin().read_line(&mut String::new())?;
        std::process::exit(1);
    }
    Ok(())
}

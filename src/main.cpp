#include "cli.h"

// ───────── 入口：解析命令行，分派到 serve / check / config / models / stats / version ─────────
int main(int argc, char** argv) {
    return lode_cli::run_cli(argc, argv);
}

#pragma once

#include "Checkpoint.hpp"

// Model 3 is Qwen3 30B A3B Instruct 2507 8-bit, model 4 DeepSeek V2 Lite Chat BF16.
std::map<std::string, Plane> largeCheckpoint(std::uint8_t model, bool routedQ4 = false);

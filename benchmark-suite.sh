#!/bin/bash
# Comprehensive benchmark suite for AKS inference engine
# Usage: ./benchmark-suite.sh [mode]
# Modes: single, batch, compare, full

set -e

SERVER="${SERVER:-http://127.0.0.1:18085}"
LOG_DIR="/tmp/aks-benchmark-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$LOG_DIR"

echo "=== AKS Inference Engine Benchmark Suite ==="
echo "Log directory: $LOG_DIR"
echo

# Check server health
echo "1. Checking server health..."
health_resp=$(curl -s "$SERVER/health" || true)
if echo "$health_resp" | grep -qiE 'ok|status'; then
    echo "   ✓ Server healthy ($health_resp)"
else
    echo "ERROR: Server not healthy (response: $health_resp)"
    exit 1
fi
echo

# Single-request benchmark
benchmark_single() {
    local tokens=$1
    local label=$2
    echo "Running single-request benchmark: $label ($tokens tokens)..."
    
    local start=$(date +%s.%N)
    local response=$(curl -s -X POST "$SERVER/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d "{
            \"messages\": [{\"role\": \"user\", \"content\": \"Write a detailed explanation of artificial intelligence.\"}],
            \"max_tokens\": $tokens,
            \"temperature\": 0,
            \"stream\": false
        }")
    local end=$(date +%s.%N)
    
    local actual_tokens=$(echo "$response" | jq -r '.usage.completion_tokens // empty')
    local prompt_tokens=$(echo "$response" | jq -r '.usage.prompt_tokens // empty')
    local duration=$(awk "BEGIN {print $end - $start}")
    local tps="0.00"
    if [ -n "$actual_tokens" ] && [ "$actual_tokens" != "null" ] && [ "$actual_tokens" -gt 0 ] 2>/dev/null; then
        tps=$(awk "BEGIN {printf \"%.2f\", $actual_tokens / $duration}")
    fi
    
    # Extract telemetry metrics if provided by AKS
    local prefill_tps=$(echo "$response" | jq -r '.aks_telemetry.prefill_tokens_per_s // empty' 2>/dev/null)
    local decode_tps=$(echo "$response" | jq -r '.aks_telemetry.decode_tokens_per_s // empty' 2>/dev/null)
    local ttft_ms=$(echo "$response" | jq -r '.aks_telemetry.ttft_ms // empty' 2>/dev/null)
    local tau=$(echo "$response" | jq -r '.aks_telemetry.tau // empty' 2>/dev/null)
    
    [ -z "$prefill_tps" ] && prefill_tps="n/a"
    [ -z "$decode_tps" ] && decode_tps="$tps"
    [ -z "$ttft_ms" ] && ttft_ms=$(awk "BEGIN {printf \"%.2f\", ($duration * 1000)}")
    [ -z "$tau" ] && tau="0.0"

    echo "   Completion Tokens: $actual_tokens (Prompt: $prompt_tokens)"
    echo "   Total Duration:    ${duration}s"
    echo "   End-to-End TPS:    ${tps} tok/s"
    echo "   Prefill TPS:       ${prefill_tps} tok/s"
    echo "   Decode TPS:        ${decode_tps} tok/s"
    echo "   TTFT:              ${ttft_ms} ms"
    echo "   Spec Tau:          ${tau}"
    echo "$label,$actual_tokens,$prompt_tokens,$duration,$tps,$prefill_tps,$decode_tps,$ttft_ms,$tau" >> "$LOG_DIR/single-request.csv"
    echo "$response" > "$LOG_DIR/response-$label.json"
    echo
}

# Batched request benchmark
benchmark_batch() {
    local batch_size=$1
    local tokens=$2
    local label=$3
    echo "Running batched benchmark: $label (batch=$batch_size, tokens=$tokens)..."
    
    local pids=()
    local start=$(date +%s.%N)
    
    for i in $(seq 1 $batch_size); do
        curl -s -X POST "$SERVER/v1/chat/completions" \
            -H "Content-Type: application/json" \
            -d "{
                \"messages\": [{\"role\": \"user\", \"content\": \"Request $i: Explain quantum computing.\"}],
                \"max_tokens\": $tokens,
                \"temperature\": 0,
                \"stream\": false
            }" > "$LOG_DIR/batch-$label-$i.json" &
        pids+=($!)
    done
    
    # Wait for all requests
    for pid in "${pids[@]}"; do
        wait $pid
    done
    
    local end=$(date +%s.%N)
    local duration=$(awk "BEGIN {print $end - $start}")
    
    # Calculate aggregate throughput
    local total_tokens=0
    for i in $(seq 1 $batch_size); do
        local tokens=$(jq -r '.usage.completion_tokens' "$LOG_DIR/batch-$label-$i.json")
        total_tokens=$((total_tokens + tokens))
    done
    
    local aggregate_tps=$(awk "BEGIN {printf \"%.2f\", $total_tokens / $duration}")
    local per_request_tps=$(awk "BEGIN {printf \"%.2f\", $aggregate_tps / $batch_size}")
    
    echo "   Total tokens: $total_tokens"
    echo "   Duration: ${duration}s"
    echo "   Aggregate throughput: ${aggregate_tps} tok/s"
    echo "   Per-request throughput: ${per_request_tps} tok/s"
    echo "$label,$batch_size,$total_tokens,$duration,$aggregate_tps,$per_request_tps" >> "$LOG_DIR/batched.csv"
    echo
}

# GPU metrics collection
collect_gpu_metrics() {
    echo "Collecting GPU metrics..."
    nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw \
        --format=csv,noheader > "$LOG_DIR/gpu-metrics.csv"
    echo "   ✓ GPU metrics saved"
    echo
}

# Service logs analysis
analyze_logs() {
    echo "Analyzing service logs..."
    local log_file="/tmp/aks-inference-benchmark.log"
    if [ ! -f "$log_file" ]; then
        log_file=$(ls -t /tmp/preb*boot.log /tmp/*boot.log /tmp/aksie*.log ~/.local/state/aksie/aksie.log 2>/dev/null | head -1 || true)
    fi
    if [ -n "$log_file" ] && [ -f "$log_file" ]; then
        tail -200 "$log_file" > "$LOG_DIR/recent-logs.txt"
        grep -E "job done|generation stats" "$LOG_DIR/recent-logs.txt" | tail -10 > "$LOG_DIR/throughput-samples.txt" || true
        grep -E "prefill|prefilled_tokens" "$LOG_DIR/recent-logs.txt" | tail -10 > "$LOG_DIR/prefill-samples.txt" || true
        echo "   ✓ Log analysis complete (source: $log_file)"
    else
        echo "   ⚠ No log file found for analysis"
    fi
    echo
}

# Generate report
generate_report() {
    echo "Generating benchmark report..."
    cat > "$LOG_DIR/REPORT.md" <<EOF
# Benchmark Report
**Date:** $(date)
**Server:** $SERVER

## Single-Request Performance

| Test | Compl Tok | Prompt Tok | Duration (s) | E2E (tok/s) | Prefill (tok/s) | Decode (tok/s) | TTFT (ms) | Tau |
|------|-----------|------------|--------------|-------------|-----------------|----------------|-----------|-----|
$(tail -n +2 "$LOG_DIR/single-request.csv" 2>/dev/null | awk -F, '{printf "| %s | %s | %s | %.2f | %s | %s | %s | %s | %s |\n", $1, $2, $3, $4, $5, $6, $7, $8, $9}' || echo "No data")

## Batched Performance

| Test | Batch Size | Total Tokens | Duration (s) | Aggregate (tok/s) | Per-Request (tok/s) |
|------|------------|--------------|--------------|-------------------|---------------------|
$(tail -n +2 "$LOG_DIR/batched.csv" 2>/dev/null | awk -F, '{printf "| %s | %s | %s | %.2f | %.2f | %.2f |\n", $1, $2, $3, $4, $5, $6}' || echo "No data")

## GPU Metrics

\`\`\`
$(cat "$LOG_DIR/gpu-metrics.csv" 2>/dev/null || echo "No data")
\`\`\`

## Recent Throughput Samples

\`\`\`
$(cat "$LOG_DIR/throughput-samples.txt" 2>/dev/null || echo "No data")
\`\`\`

## Configuration

- Service: aks-inference-benchmark.service
- Environment: AKS_GRAPH=1, AKS_PERSISTENT=1
- Model: Qwen 3.8 Flash NVFP4
- Hardware: RTX PRO 6000 Blackwell

## Analysis

EOF
    
    echo "   ✓ Report saved to $LOG_DIR/REPORT.md"
    echo
}

# Main execution
MODE=${1:-full}

case $MODE in
    single)
        benchmark_single 100 "short"
        benchmark_single 500 "medium"
        benchmark_single 1000 "long"
        collect_gpu_metrics
        analyze_logs
        generate_report
        ;;
    batch)
        benchmark_batch 4 200 "batch4"
        benchmark_batch 8 200 "batch8"
        benchmark_batch 16 200 "batch16"
        ;;
    compare)
        echo "=== Before/After Comparison ==="
        echo "Run this script before and after optimizations to compare results"
        echo
        benchmark_single 500 "baseline"
        collect_gpu_metrics
        ;;
    full|*)
        echo "=== Full Benchmark Suite ==="
        echo
        
        # Single-request tests
        echo "--- Single-Request Performance ---"
        benchmark_single 100 "short"
        benchmark_single 500 "medium"
        benchmark_single 1000 "long"
        
        # Batched tests
        echo "--- Batched Performance ---"
        benchmark_batch 4 200 "batch4"
        benchmark_batch 8 200 "batch8"
        benchmark_batch 16 200 "batch16"
        
        # GPU metrics
        collect_gpu_metrics
        
        # Log analysis
        analyze_logs
        
        # Generate report
        generate_report
        
        echo "=== Benchmark Complete ==="
        echo "Results saved to: $LOG_DIR"
        echo "Report: $LOG_DIR/REPORT.md"
        ;;
esac

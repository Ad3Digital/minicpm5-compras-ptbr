#!/usr/bin/env bash
# Orquestra alocação da GPU no Colab, upload, treino/eval/GGUF, download pro HDD (/mnt/D) e desligamento garantido.
set -uo pipefail

COLAB="$HOME/.local/bin/colab"
S="minicpm5ptbr"
PROJ="$HOME/Projects/minicpm5-compras-ptbr"
DEST="/mnt/D/modelos/minicpm5-compras-ptbr"
TMPD="$(mktemp -d)"
mkdir -p "$DEST"

desliga() {
  rm -rf "$TMPD"
  echo "[$(date +%T)] Desligando GPU do Colab..."
  timeout 120 "$COLAB" stop --all 2>&1 || true
  for ep in $(timeout 60 "$COLAB" sessions 2>&1 | awk '/^\[\?\]/{print $2}'); do
    timeout 120 "$COLAB" stop -s "$ep" 2>&1 || true
  done
  timeout 60 "$COLAB" usage 2>&1 || true
  echo "[$(date +%T)] GPU_DESLIGADA"
}
trap desliga EXIT

exec_py() {
  local code="$1"
  local to="${2:-150}"
  printf '%s\n' "$code" > "$TMPD/cmd.py"
  timeout "$((to + 30))" "$COLAB" exec -s "$S" --timeout "$to" -f "$TMPD/cmd.py" 2>&1
}

echo "[$(date +%T)] Alocando GPU (L4 ou A100)..."
ALLOC=0
if timeout 60 "$COLAB" sessions 2>&1 | grep -q "\[$S\]"; then
  echo "[$(date +%T)] Reutilizando sessao ativa: $S"
  ALLOC=1
else
  for g in L4 A100 T4; do
    if timeout 300 "$COLAB" new -s "$S" --gpu "$g" 2>&1; then
      if timeout 60 "$COLAB" sessions 2>&1 | grep -q "\[$S\]"; then
        echo "[$(date +%T)] GPU alocada: $g"
        ALLOC=1
        break
      fi
    fi
  done
fi
if [ "$ALLOC" -ne 1 ]; then
  echo "[$(date +%T)] ERRO: Nao foi possivel alocar GPU no Colab."
  exit 1
fi

echo "[$(date +%T)] Preparando pastas e instalando pacotes no Colab..."
exec_py "import os, subprocess, sys
os.makedirs('/content/proj/dados', exist_ok=True)
os.makedirs('/content/out', exist_ok=True)
r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--upgrade', 'transformers', 'peft', 'accelerate', 'safetensors', 'sentencepiece', 'gguf'], capture_output=True, text=True)
print('PIP_RC', r.returncode, r.stderr[-300:] if r.returncode else 'OK')
assert r.returncode == 0
" 300 || { echo "[$(date +%T)] ERRO no prep/pip"; exit 1; }

up() {
  for t in 1 2 3; do
    if timeout 180 "$COLAB" upload -s "$S" "$1" "$2" 2>&1 | grep -qiE "uploaded|ok|100%"; then
      return 0
    fi
    sleep 5
  done
  echo "[$(date +%T)] ERRO upload: $1 -> $2"
  return 1
}

echo "[$(date +%T)] Subindo codigo e dataset..."
up "$PROJ/gerar_dataset.py" /content/proj/gerar_dataset.py || exit 1
up "$PROJ/avaliar.py" /content/proj/avaliar.py || exit 1
up "$PROJ/dados/treino.jsonl" /content/proj/dados/treino.jsonl || exit 1
up "$PROJ/dados/prova.jsonl" /content/proj/dados/prova.jsonl || exit 1
up "$PROJ/colab/treinar_minicpm5.py" /content/proj/treinar_minicpm5.py || exit 1

echo "[$(date +%T)] Disparando treino + eval + conversao GGUF em background no Colab..."
exec_py "import pathlib, subprocess
p = subprocess.Popen(['python3', '-u', '/content/proj/treinar_minicpm5.py'], stdout=open('/content/out/run.log', 'w'), stderr=subprocess.STDOUT)
pathlib.Path('/content/out/PID').write_text(str(p.pid))
print('STARTED_PID', p.pid)
" 90 || { echo "[$(date +%T)] ERRO ao iniciar treinar_minicpm5.py"; exit 1; }

echo "[$(date +%T)] Acompanhando execucao (keepalive a cada 45s)..."
DONE=0
for i in $(seq 1 90); do
  sleep 45
  ST=$(exec_py "import os, pathlib
p = pathlib.Path('/content/out/run.log')
lines = p.read_text(errors='replace').splitlines()[-3:] if p.exists() else []
done = os.path.exists('/content/out/DONE')
fail = os.path.exists('/content/out/FAIL')
pid_f = pathlib.Path('/content/out/PID')
alive = False
if pid_f.exists():
    try:
        os.kill(int(pid_f.read_text().strip()), 0)
        alive = True
    except Exception:
        alive = False
state = 'DONE' if done else ('FAIL' if fail else ('RUN' if alive else 'DEAD'))
print(state, '|', ' // '.join(lines))
" 90 | tail -n 3)
  echo "[$(date +%T)] poll#$i: $ST"
  if echo "$ST" | grep -q "^DONE "; then
    DONE=1
    break
  fi
  if echo "$ST" | grep -qE "^(FAIL|DEAD) "; then
    echo "[$(date +%T)] Processo encerrou com falha!"
    break
  fi
done

echo "[$(date +%T)] Baixando logs e resultados para o HDD ($DEST)..."
for f in run.log eval_base.json eval_lora.json resumo.json minicpm5-2b-ptbr-compras-lora.tar.gz MiniCPM5-2B-PTBR-Compras-Q4_K_M.gguf; do
  timeout 600 "$COLAB" download -s "$S" "/content/out/$f" "$DEST/$f" 2>&1 | tail -n 2 || true
done

ls -lh "$DEST"
if [ "$DONE" -eq 1 ]; then
  echo "[$(date +%T)] SUCESSO_TOTAL"
  exit 0
else
  echo "[$(date +%T)] FALHOU_OU_INCOMPLETO"
  exit 1
fi

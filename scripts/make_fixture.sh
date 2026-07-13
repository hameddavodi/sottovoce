#!/bin/sh
# Synthesize the offline E2E test fixture (ADR-11, SPEC §8 WP11).
#
# Uses macOS `say` with an installed Italian voice to speak ~10 sentences of
# natural meeting-style Italian, then converts the result to 16 kHz mono
# 16-bit PCM WAV via `afconvert` -- the exact format the backend's
# `wave`-module FileCapture (WP9, SPEC §4) and mlx-whisper expect.
#
# Idempotent: always regenerates fixtures/italian_30s.wav from scratch.
set -eu

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
FIXTURES_DIR="$REPO_ROOT/fixtures"
OUTPUT_WAV="$FIXTURES_DIR/italian_30s.wav"

TARGET_MIN_SECONDS=30
MAX_REPEATS=6

# Natural meeting-style Italian, ~10 sentences. At macOS `say`'s default
# rate this already runs well past 30 s; the duration check below pads by
# repeating the whole block if a given voice speaks faster than expected.
SENTENCES="Buongiorno a tutti, grazie per essere qui puntuali questa mattina. \
Iniziamo subito con una rapida panoramica dei risultati del trimestre. \
Come potete vedere dai dati, le vendite sono cresciute del dodici per cento rispetto al periodo precedente. \
Il team marketing ha lanciato tre nuove campagne che hanno portato ottimi risultati. \
Tuttavia dobbiamo affrontare alcune sfide legate alla catena di approvvigionamento. \
Il reparto logistico sta lavorando per ridurre i tempi di consegna entro la fine del mese. \
Passiamo ora al budget previsto per il prossimo semestre. \
Chiedo al responsabile finanziario di condividere lo schermo con il resto del gruppo. \
Se avete domande o osservazioni, potete intervenire liberamente durante la presentazione. \
Concludiamo la riunione con un breve riepilogo delle azioni da intraprendere entro la prossima settimana."

VOICE="$(say -v '?' | awk '/it_IT/{print $1; exit}')"
if [ -z "$VOICE" ]; then
  echo "make_fixture.sh: no Italian voice installed." >&2
  echo "  Add one in System Settings > Accessibility > Spoken Content >" >&2
  echo "  System Voice > Manage Voices..., then pick an Italian voice" >&2
  echo "  (e.g. Alice, Luca, Federica) and download it." >&2
  exit 1
fi
echo "make_fixture.sh: using voice '$VOICE'" >&2

mkdir -p "$FIXTURES_DIR"

TMP_AIFF="$(mktemp -t sottovoce_fixture).aiff"
cleanup() {
  rm -f "$TMP_AIFF"
}
trap cleanup EXIT INT TERM

duration_seconds() {
  afinfo "$1" | awk '/estimated duration/{print $3}'
}

TEXT="$SENTENCES"
say -v "$VOICE" -o "$TMP_AIFF" "$TEXT"
DURATION="$(duration_seconds "$TMP_AIFF")"

REPEATS=1
while [ "$(awk -v d="$DURATION" -v t="$TARGET_MIN_SECONDS" 'BEGIN{print (d < t) ? 1 : 0}')" = "1" ]; do
  REPEATS=$((REPEATS + 1))
  if [ "$REPEATS" -gt "$MAX_REPEATS" ]; then
    echo "make_fixture.sh: could not reach ${TARGET_MIN_SECONDS}s after $MAX_REPEATS repeats (last: ${DURATION}s)" >&2
    exit 1
  fi
  echo "make_fixture.sh: ${DURATION}s < ${TARGET_MIN_SECONDS}s, padding (repeat $REPEATS)" >&2
  TEXT="$TEXT $SENTENCES"
  say -v "$VOICE" -o "$TMP_AIFF" "$TEXT"
  DURATION="$(duration_seconds "$TMP_AIFF")"
done

rm -f "$OUTPUT_WAV"
afconvert -f WAVE -d LEI16@16000 -c 1 "$TMP_AIFF" "$OUTPUT_WAV"

FINAL_DURATION="$(duration_seconds "$OUTPUT_WAV")"
echo "make_fixture.sh: wrote $OUTPUT_WAV (${FINAL_DURATION}s, voice=$VOICE)"

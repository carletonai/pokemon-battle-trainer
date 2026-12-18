#!/bin/bash
# Packs the Player for the pkmn.ai arena: a folder with its own Python and numpy and an
# executable "run", the arena's "native bundle". See "Enter the arena" in the README.
#   bash bundle.sh data/player-ou.pt                             for the arena's Mac
#   bash bundle.sh data/player-ou.pt x86_64-unknown-linux-gnu    for a Linux PC, to try it out
set -euo pipefail
checkpoint=$1 target=${2:-aarch64-apple-darwin}
release=https://github.com/astral-sh/python-build-standalone/releases/download/20261211
case $target in
    aarch64-apple-darwin) wheel=macosx_14_0_arm64 zig=aarch64-macos ;;
    aarch64-unknown-linux-gnu) wheel=manylinux_2_28_aarch64 zig=aarch64-linux-gnu.2.28 ;;
    x86_64-unknown-linux-gnu) wheel=manylinux_2_28_x86_64 zig=x86_64-linux-gnu.2.28 ;;
    *) echo "bundle.sh does not know the target $target" >&2; exit 1 ;;
esac
out=dist/$target
rm -rf "$out"
mkdir -p "$out"
curl -sSL "$release/cpython-3.12.16+20261211-$target-install_only_stripped.tar.gz" | tar -xz -C "$out"
python -m pip download --quiet --no-deps --only-binary=:all: --python-version 3.12 \
    --platform "$wheel" -d "$out/wheel" numpy==2.5.5
unzip -q "$out"/wheel/numpy-*.whl -d "$out/python/lib/python3.12/site-packages"
# what the Player does not need
rm -rf "$out/wheel" "$out"/python/{include,share} \
    "$out"/python/lib/python3.12/{test,idlelib,tkinter,ensurepip,turtledemo}
find "$out" -name __pycache__ -prune -exec rm -r {} +
python agent.py "$out/weights.npz" --export "$checkpoint"
cp agent.py fast_env.py lookahead.py gen1_data.json gen1ou_sets.json "$out"
# the fast engine for the target, which the look-ahead plays on
(cd engine && zig build -Dshowdown -Dlog -Dpic -Doptimize=ReleaseFast -Dtarget=$zig --prefix "$OLDPWD/$out/engine")
zig cc -O2 -shared -fPIC -target $zig -I"$out/engine/include" fast_env.c \
    "$out/engine/lib/libpkmn-showdown.a" -o "$out/libfast_env.so"
rm -r "$out/engine"
cat > "$out/run" <<'EOF'
#!/bin/sh
DIR="$(cd "$(dirname "$0")" && pwd)"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
exec "$DIR/python/bin/python3" -u "$DIR/agent.py" "$DIR/weights.npz"
EOF
chmod +x "$out/run"
tar --zstd -cf "dist/player-$target.tar.zst" -C "$out" .
echo "dist/player-$target.tar.zst: $(du -m "dist/player-$target.tar.zst" | cut -f1) MiB packed," \
    "$(du -sm "$out" | cut -f1) MiB unpacked, $(find "$out" | wc -l) files (the arena allows 500 MiB and 25,000)"

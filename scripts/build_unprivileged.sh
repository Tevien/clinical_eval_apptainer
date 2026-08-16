#!/bin/bash
# Build shfm.sif WITHOUT root, setuid apptainer, or user namespaces.
#
# The normal build is:   apptainer build shfm.sif Apptainer.def
# but that requires either a setuid Apptainer install or unprivileged user
# namespaces. Some hardened HPC clusters disable both
# (user.max_user_namespaces = 0), in which case `apptainer build` and even
# `apptainer exec` fail on that machine. This script produces an identical
# image using only operations that work fully unprivileged:
#   pull OCI image -> unsquashfs -> inject files -> mksquashfs -> sif add
#
# Run it from the repository root. Requires: apptainer >= 1.1, python3+pip,
# unzip, internet access. The resulting shfm.sif runs normally on any
# machine where Apptainer containers can run.

set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
BUILD=$(mktemp -d "${TMPDIR:-/tmp}/shfm_build.XXXXXX")
trap 'rm -rf "$BUILD"' EXIT
cd "$BUILD"

APPT_BIN=$(dirname "$(command -v apptainer)")/../libexec/apptainer/bin
MKSQ=$(command -v mksquashfs || echo "$APPT_BIN/mksquashfs")
UNSQ=$(command -v unsquashfs || echo "$APPT_BIN/unsquashfs")

echo "==> 1/5 pulling base image (docker://python:3.12-slim)"
apptainer pull base.sif docker://python:3.12-slim

echo "==> 2/5 extracting root filesystem"
# the FS partition is the descriptor of type "FS" (usually ID 4)
FS_ID=$(apptainer sif list base.sif | awk -F'|' '/FS \(Squashfs/{gsub(/ /,"",$1); print $1}')
apptainer sif dump "$FS_ID" base.sif > base.squashfs
"$UNSQ" -q -d rootfs base.squashfs > /dev/null

echo "==> 3/5 injecting pandas and the SHFM code"
python3 -m pip download -q --only-binary=:all: --python-version 3.12 \
    --platform manylinux2014_x86_64 --implementation cp -d wheels "pandas>=2.0"
for w in wheels/*.whl; do
    unzip -qo "$w" -d rootfs/usr/local/lib/python3.12/site-packages
done
mkdir -p rootfs/opt/shfm
cp "$REPO"/src/*.py rootfs/opt/shfm/

# runscript: same dispatcher as in Apptainer.def
cat > rootfs/.singularity.d/runscript <<'EOF'
#!/bin/sh
cmd="$1"
if [ -z "$cmd" ]; then
    echo "No command given. Showing help:"
    cat /.singularity.d/runscript.help 2>/dev/null
    exit 0
fi
shift
case "$cmd" in
    score)
        exec python /opt/shfm/shfm.py "$@" ;;
    template)
        exec python -c "import sys; sys.path.insert(0,'/opt/shfm'); import shfm; shfm.write_template(sys.argv[1])" "$@" ;;
    evaluate)
        exec python /opt/shfm/evaluate.py "$@" ;;
    extract-mimic)
        exec python /opt/shfm/extract_mimic.py "$@" ;;
    *)
        echo "Unknown command: $cmd"
        echo "Valid commands: template, score, evaluate, extract-mimic"
        exit 1 ;;
esac
EOF
chmod 755 rootfs/.singularity.d/runscript
sed -n '/%help/,/%runscript/p' "$REPO/Apptainer.def" | sed '1d;$d;s/^    //' \
    > rootfs/.singularity.d/runscript.help

echo "==> 4/5 repacking"
"$MKSQ" rootfs rootfs.squashfs -noappend -all-root -quiet -no-progress

echo "==> 5/5 assembling SIF"
rm -f "$REPO/shfm.sif"
apptainer sif new "$REPO/shfm.sif"
apptainer sif add --datatype 1 --groupid 1 "$REPO/shfm.sif" "$REPO/Apptainer.def"
apptainer sif add --datatype 4 --parttype 2 --partfs 1 --partarch 2 \
    --groupid 1 "$REPO/shfm.sif" rootfs.squashfs

apptainer sif list "$REPO/shfm.sif"
echo "Done: $REPO/shfm.sif"

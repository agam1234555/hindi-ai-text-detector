#!/bin/bash
# usage: pull.sh repo tag out
repo=$1; tag=$2; out=$3
T=$(curl -s "https://auth.docker.io/token?service=registry.docker.io&scope=repository:$repo:pull" | python3 -c 'import sys,json;print(json.load(sys.stdin)["token"])')
M=$(curl -s -H "Authorization: Bearer $T" -H "Accept: application/vnd.oci.image.manifest.v1+json, application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.v2+json" "https://registry-1.docker.io/v2/$repo/manifests/$tag")
echo "$M" > $out.manifest.json
D=$(echo "$M" | python3 -c 'import sys,json;m=json.load(sys.stdin);ls=[l for l in m.get("layers",[]) if "gguf" in l.get("mediaType","")];print(ls[0]["digest"] if ls else "")')
echo "digest=$D"
[ -z "$D" ] && exit 1
curl -sL -H "Authorization: Bearer $T" "https://registry-1.docker.io/v2/$repo/blobs/$D" -o $out
ls -la $out

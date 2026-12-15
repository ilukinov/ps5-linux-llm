#!/bin/sh
# prints peak GTT MiB every 5 s while running on the PS5 (run via ssh, in background)
f=/sys/class/drm/card0/device/mem_info_gtt_used; peak=0
while :; do v=$(( $(cat $f)/1048576 )); [ $v -gt $peak ] && peak=$v; echo "$peak" > /tmp/gtt_peak; sleep 1; done

#!/usr/bin/env bash
#
herbiedss dss --date 2026-11-24 \
--model gfs --product pgrb2.0p50 \
--fxx 3-9:3 \
--subset ":PRATE:surface:(?:[0-9]+ hour fcst):" \
--boundary "-81.6251 6.8749 -77.8749 10.6251" --bbox-epsg 4326 \
--save-dir "C:\\Users\\Public\\RTS\\data" \
--dssfile "C:\\Users\\Public\\RTS\\database\\precip.dss"

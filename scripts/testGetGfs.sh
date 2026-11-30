#!/usr/bin/env bash
#
herbiedss dss --date "2026-11-30" \
--model gfs --product pgrb2full.0p50 \
--fxx 9 \
--subset ":PRATE:surface:.* hour ave fcst:" \
--boundary "-81.6251 6.8749 -77.8749 10.6251" --bbox-epsg 4326 \
--dssfile "C:\\Users\\Public\\RTS\\database\\precip.dss" \
--bpart "PANAMA" \
--fpart "GFS-AVE-PGRB2FULL.0P50"

@echo off
setlocal EnableDelayedExpansion

if "%~1"=="" goto usage

set "numbers=%~1"

@rem Must start with a digit and contain only digits, commas, hyphens, colons
echo "%numbers%"| findstr /r /c:"^\"[0-9][0-9,:-]*\"$" >nul || goto usage
@rem Must contain a range or list (-, :, or ,) or be a single number
@rem (single numbers like 6 are allowed by the check above)

@rem setting the venv location
set "HERBIEDSS=C:\Users\h3echjsg\repositories\herbiedss\.venv\Scripts\herbiedss"
set "PY=C:\Users\h3echjsg\repositories\herbiedss\.venv\Scripts\python.exe"
@REM  set "HERBIEDSS=C:\Users\Public\RTS\.venv\Scripts\herbiedss"
@REM  set "PY=C:\Users\Public\RTS\.venv\Scripts\python.exe"

if not exist "%PY%" (
  echo ERROR: Python not found in .venv
  pause
  exit /b 1
)

@rem using python to get the UTC forecast cycle from the current time
for /f "usebackq delims=" %%I in (`%PY% -c "from datetime import datetime, timezone;from zoneinfo import ZoneInfo;d=datetime.now(ZoneInfo('America/Panama'));d=d.replace(hour=(d.hour//6)*6,minute=0,second=0,microsecond=0);print(d.replace(tzinfo=None).isoformat(timespec='minutes'))"`) do set "UTC_CYCLE=%%I"

if not exist "%HERBIEDSS%.exe" (
  echo ERROR: Script not found: %HERBIEDSS%
  pause
  exit /b 1
)

echo ==== Executing herbiedss for model cycle %UTC_CYCLE% ====
echo ==== Forecast hours !numbers! ====
%HERBIEDSS% dss --date %UTC_CYCLE% ^
--model gfs --product pgrb2full.0p50 ^
--fxx !numbers! --subset ":PRATE:surface:.* hour fcst:" ^
--boundary "-81.6251 6.8749 -77.8749 10.6251" --bbox-epsg 4326 ^
--dssfile "C:\Users\Public\RTS\database\precipgrids.dss" ^
--bpart "PANAMA" ^
--fpart "GFS-PGRB2.0P25"

exit /b 0

:usage
>&2 echo Usage: %~nx0 "fxx"
>&2 echo Examples: %~nx0 "1-120,123-384:3"
>&2 echo           %~nx0 "6-48"
>&2 echo           %~nx0 "123-384:3"
>&2 echo           %~nx0 "6,12,24"
exit /b 1

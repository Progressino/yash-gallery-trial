"""Push endpoint used by the factory fingerprint machine."""
from fastapi import APIRouter, Request
from fastapi.responses import PlainTextResponse

from ..services.hrm_device_push import device_handshake, ingest_attlog

router = APIRouter()


@router.api_route("/cdata", methods=["GET", "POST"])
@router.api_route("/cdata.aspx", methods=["GET", "POST"])
async def cdata(request: Request):
    sn = request.query_params.get("SN") or request.query_params.get("sn") or ""
    table = (request.query_params.get("table") or "").strip().upper()
    if request.method == "GET" or not table:
        return PlainTextResponse(device_handshake(sn))
    if table != "ATTLOG":
        # User photos and finger templates are not stored.
        return PlainTextResponse("OK")
    body = (await request.body()).decode("utf-8", "replace")
    stamp = request.query_params.get("Stamp") or request.query_params.get("stamp") or ""
    return PlainTextResponse(ingest_attlog(sn, body, stamp))


@router.api_route("/getrequest", methods=["GET", "POST"])
@router.api_route("/getrequest.aspx", methods=["GET", "POST"])
async def getrequest():
    return PlainTextResponse("OK")


@router.api_route("/devicecmd", methods=["GET", "POST"])
async def devicecmd():
    return PlainTextResponse("OK")


@router.api_route("/registry", methods=["GET", "POST"])
async def registry(request: Request):
    sn = request.query_params.get("SN") or request.query_params.get("sn") or ""
    return PlainTextResponse(device_handshake(sn))

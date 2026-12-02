"""Routes of the model distribution for the STATIONS (token): ready / download / result. How it works: app/modelsync.py. Admin side: Stations page."""
from typing import Dict, List, Literal, Optional

from fastapi import Depends
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from fada_common import errors
from fada_common import examples as ex
from fada_common.examples import code_samples
from fada_common.modelsync import POLL_SECONDS, ModelSync


class ModelInfo(BaseModel):
    name: str = Field(max_length=80, description="model name, e.g. yolo26s-seg")
    version: str = Field(max_length=60, description="model version the station runs")
    sha256: Optional[str] = Field(None, max_length=64, description="SHA-256 of the model file the station runs (lets the server see that it already has a version)")
    size: Optional[Literal["s", "x"]] = Field(None, description="s or x: the order of this size is handed over first")


class ReadyIn(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": ex.STATION_READY_IN})
    ready: bool = Field(description="true = the station is free (no FPD in progress, decided by the station): a new model is only handed over when true")
    model: Optional[ModelInfo] = Field(None, description="the model the station runs now")
    models: Optional[Dict[Literal["s", "x"], ModelInfo]] = Field(None, description="every model the station holds, by size")
    postponed: Optional[List[int]] = Field(None, max_length=100, description="orders the operator said No to: not handed over now (the station asks again after its next finished FPD)")
    free_mb: Optional[float] = Field(None, ge=0, description="free disk space of the station in MB (the server refuses an order that does not fit)")


class CommandModel(BaseModel):
    name: str
    version: str
    size: Optional[str] = Field(None, description="s or x")
    sha256: str = Field(description="SHA-256 of the file: the station checks it before loading")
    bytes: int


class Command(BaseModel):
    id: int
    action: Literal["install", "rollback"] = Field(description="install = a new version; rollback = an older version (the station keeps ONE model, so it is downloaded again)")
    model: CommandModel
    signature: str = Field(description="HMAC-SHA256 hex of 'id|action|name|version|sha256|station_id' with the key SHA-256(station token); the station refuses an order without a valid signature")
    download: str = Field(description="path of the file (GET, same token)")
    queued: int = Field(0, description="how many more orders are waiting for this station after this one")
    pending: List[dict] = Field(default_factory=list, description="this order and the waiting ones (id, action, size, version): what the operator is asked to approve")


class ReadyOut(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": ex.STATION_READY_OUT})
    recorded: bool
    poll_seconds: int = Field(description="how often the station should call this route")
    command: Optional[Command] = Field(None, description="the pending order, or null")


class ResultIn(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": ex.STATION_RESULT_IN})
    status: Literal["postponed", "downloading", "active", "failed"] = Field(description="postponed: the operator said No; downloading: started; active: the new model passed the test image and is in use; failed: the station keeps its old model")
    detail: Optional[str] = Field(None, max_length=300, description="reason of a failure")


class ResultOut(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": ex.STATION_RESULT_OUT})
    recorded: bool
    status: str


def install_station_sync(app, settings, station, errs, ErrorBody):
    sync = ModelSync(settings.data_dir, settings.stations_file)

    @app.post("/v1/station/ready", response_model=ReadyOut, responses=errs("station_ready", 400, 401, 500), tags=["station"], openapi_extra=code_samples("station_ready"))
    async def station_ready(body: ReadyIn, station_id: str = Depends(station)):
        """The station says every 30 s that it is alive and whether it is free (no FPD in progress). Also counts as activity (online status of the admin pages).
        The answer carries the pending model order: a new model when `ready` is true, a roll back at any time. Not needed for detection: a station that never calls this simply never gets a model order."""
        model = body.model.model_dump() if body.model else None
        models = {k: v.model_dump() for k, v in body.models.items()} if body.models else None
        def work():
            sync.heartbeat(station_id, body.ready, model, body.free_mb, models)
            return sync.deliver(station_id, body.ready, model, body.free_mb, models, body.postponed)
        cmd = await run_in_threadpool(work)
        return {"recorded": True, "poll_seconds": POLL_SECONDS, "command": cmd}

    def own_order(cid, station_id):
        row = sync.get(cid)
        if row is None:
            raise errors.ApiError("INVALID_INPUT", "unknown order")
        if row["station_id"] != station_id:
            raise errors.ApiError("UNAUTHORIZED", "this order belongs to another station", 403)
        return row

    @app.get("/v1/station/command/{command_id}/model", responses={200: {"content": {"application/octet-stream": {}}, "description": "the model file (.pt)"}, **errs("station_model", 400, 401, 403)},
             tags=["station"], openapi_extra=code_samples("station_model"))
    async def station_model(command_id: int, station_id: str = Depends(station)):
        """Download the model of an order that was handed to this station (status sent or downloading)."""
        row = own_order(command_id, station_id)
        if row["status"] not in ("sent", "downloading"):
            raise errors.ApiError("INVALID_INPUT", f"the order is {row['status']}: no download expected")
        p = sync.store.path(row["version"], row["size"])
        if p is None:
            raise errors.ApiError("INVALID_INPUT", "the version is no longer in the model store")
        return FileResponse(p, media_type="application/octet-stream", filename=f"{row['version']}.pt")

    @app.post("/v1/station/command/{command_id}/result", response_model=ResultOut, responses=errs("station_result", 400, 401, 403, 500), tags=["station"], openapi_extra=code_samples("station_result"))
    async def station_result(command_id: int, body: ResultIn, station_id: str = Depends(station)):
        """The station reports a step of the order: postponed (the operator said No), downloading, active (new model in use) or failed (old model kept, with the reason)."""
        order = own_order(command_id, station_id)
        try:
            st = await run_in_threadpool(sync.result, command_id, body.status, body.detail)
        except ValueError as e:
            raise errors.ApiError("INVALID_INPUT", str(e))
        notes = getattr(app.state, "notifications", None)
        if st == "refused" and notes is not None:   # the central server: tell the administrators
            await run_in_threadpool(notes.add_model_refused, station_id, order["action"], order["version"], order["size"])
        return {"recorded": True, "status": st}

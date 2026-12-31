"""
Outbound security webhook management routes.
Module: src/api/routes_webhooks.py
"""

from fastapi import FastAPI, HTTPException

from src.face_recognition_system import FaceRecognitionSystem
from src.api.schemas import WebhookTestRequest, WebhookConfigRequest, WebhookStatusResponse


def register_webhook_routes(app: FastAPI) -> None:
    # -----------------------------------------------------------------------
    # Webhook Management Endpoints
    # -----------------------------------------------------------------------

    @app.get("/api/v1/webhooks", response_model=WebhookStatusResponse, tags=["Security Webhooks"],
             summary="Query Outbound Security Webhook Status & Telemetry")
    async def get_webhook_status():
        """
        Query registered webhook endpoints, delivery counters, and rate-limiting status.
        """
        sys_instance: FaceRecognitionSystem = app.state.system
        dispatcher = getattr(sys_instance, 'webhook_dispatcher', None)

        if dispatcher is None:
            return WebhookStatusResponse(
                enabled=False,
                endpoints=[],
                cooldown_seconds=30.0,
                total_dispatched=0,
                total_failed=0,
                total_suppressed=0
            )

        return WebhookStatusResponse(
            enabled=dispatcher.enabled,
            endpoints=list(dispatcher.endpoints),
            cooldown_seconds=dispatcher.cooldown_seconds,
            total_dispatched=dispatcher.total_dispatched,
            total_failed=dispatcher.total_failed,
            total_suppressed=dispatcher.total_suppressed
        )

    @app.post("/api/v1/webhooks/test", tags=["Security Webhooks"],
              summary="Send Test Ping to a Destination Webhook URL")
    async def test_webhook_endpoint(payload: WebhookTestRequest):
        """
        Send a test alert payload to verify connectivity with a webhook receiver.
        """
        sys_instance: FaceRecognitionSystem = app.state.system
        dispatcher = getattr(sys_instance, 'webhook_dispatcher', None)
        if dispatcher is None:
            raise HTTPException(status_code=500, detail="Webhook dispatcher is uninitialized.")

        result = dispatcher.send_test_ping(payload.endpoint_url)
        return result

    @app.post("/api/v1/webhooks/endpoint", response_model=WebhookStatusResponse, tags=["Security Webhooks"],
              summary="Register or Toggle Outbound Webhook Endpoint")
    async def register_webhook_endpoint(payload: WebhookConfigRequest):
        """
        Add a destination URL to the active webhook alert dispatcher.
        """
        sys_instance: FaceRecognitionSystem = app.state.system
        dispatcher = getattr(sys_instance, 'webhook_dispatcher', None)
        if dispatcher is None:
            raise HTTPException(status_code=500, detail="Webhook dispatcher is uninitialized.")

        dispatcher.add_endpoint(payload.endpoint_url)
        dispatcher.enabled = payload.enabled
        return WebhookStatusResponse(
            enabled=dispatcher.enabled,
            endpoints=list(dispatcher.endpoints),
            cooldown_seconds=dispatcher.cooldown_seconds,
            total_dispatched=dispatcher.total_dispatched,
            total_failed=dispatcher.total_failed,
            total_suppressed=dispatcher.total_suppressed
        )

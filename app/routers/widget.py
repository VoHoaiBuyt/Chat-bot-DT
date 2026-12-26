"""Team-authenticated widget management CRUD and public embeddable widget endpoints."""

from __future__ import annotations

import hashlib
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status

from app.auth import TeamContext, require_team_auth
from app.core.security import (
    VisitorSessionTokenService,
    validate_external_conversation_id,
)
from app.db import Database
from app.schemas import (
    ChatRequest,
    ChatResponse,
    ConversationHistoryResponse,
    ConversationMessage,
    DeleteResponse,
    PublicWidgetConfigResponse,
    WidgetConfigListResponse,
    WidgetConfigResponse,
    WidgetCreate,
    WidgetUpdate,
)
from app.services.chat_service import ChatService
from app.services.widget_service import WidgetService, WidgetVisitorRateLimiter

router = APIRouter(tags=["Quản lý Widget"])

WIDGET_JS_PATH = Path(__file__).resolve().parent.parent / "static" / "widget.js"


def _get_widget_service(request: Request) -> WidgetService:
    service = getattr(request.app.state, "widget_service", None)
    if service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Widget service not initialized",
        )
    return service


def _extract_widget_key(request: Request, widget_key: str | None = None) -> str:
    header_key = (request.headers.get("X-Widget-Key") or "").strip()
    if header_key:
        return header_key
    return (widget_key or "").strip()


def _extract_visitor_token(request: Request, session_token: str | None = None) -> str:
    header_token = (request.headers.get("X-Visitor-Token") or "").strip()
    if header_token:
        return header_token
    return (session_token or "").strip()


def _require_valid_visitor_token(
    request: Request,
    *,
    team_id: str,
    user_id: str,
    conversation_id: str,
    widget_key: str,
    session_token: str | None = None,
) -> None:
    token = _extract_visitor_token(request, session_token)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing visitor session token",
        )
    token_service: VisitorSessionTokenService = request.app.state.visitor_token_service
    if not token_service.verify_token(
        token,
        team_id=team_id,
        user_id=user_id,
        conversation_id=conversation_id,
        channel="widget",
        widget_key=widget_key,
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid visitor session token",
        )


def _resolve_public_widget_from_request(
    request: Request,
    widget_key: str | None = None,
) -> tuple[str, dict, str]:
    service = _get_widget_service(request)
    resolved_key_input = _extract_widget_key(request, widget_key)
    return service.resolve_public_widget(
        resolved_key_input,
        request.headers.get("Origin"),
        request.headers.get("Referer"),
    )


@router.get(
    "/v1/widgets",
    response_model=WidgetConfigListResponse,
    summary="[Quản trị] Danh sách cấu hình widget",
    description="API quản trị (yêu cầu API key của team): liệt kê tất cả widget chat nhúng website thuộc team.",
)
def list_widgets(
    request: Request,
    team: TeamContext = Depends(require_team_auth),
) -> WidgetConfigListResponse:
    service = _get_widget_service(request)
    return service.list_widgets(team.team_id)


@router.post(
    "/v1/widgets",
    response_model=WidgetConfigResponse,
    status_code=status.HTTP_201_CREATED,
    summary="[Quản trị] Tạo widget chat mới",
    description="API quản trị (yêu cầu API key của team): khởi tạo cấu hình widget chat nhúng website kèm widget key và danh sách domain được phép.",
)
def create_widget(
    payload: WidgetCreate,
    request: Request,
    team: TeamContext = Depends(require_team_auth),
) -> WidgetConfigResponse:
    service = _get_widget_service(request)
    return service.create_widget(team.team_id, payload)


@router.get(
    "/v1/widgets/{widget_id}",
    response_model=WidgetConfigResponse,
    summary="[Quản trị] Xem chi tiết widget",
    description="API quản trị (yêu cầu API key của team): lấy cấu hình đầy đủ và widget key của một widget theo `widget_id`.",
)
def get_widget(
    widget_id: str,
    request: Request,
    team: TeamContext = Depends(require_team_auth),
) -> WidgetConfigResponse:
    service = _get_widget_service(request)
    item = service.get_widget(team.team_id, widget_id)
    if item is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Widget not found")
    return item


@router.put(
    "/v1/widgets/{widget_id}",
    response_model=WidgetConfigResponse,
    summary="[Quản trị] Cập nhật cấu hình widget",
    description="API quản trị (yêu cầu API key của team): cập nhật giao diện, màu sắc, domain cho phép, lời chào và kênh liên hệ hỗ trợ của widget.",
)
def update_widget(
    widget_id: str,
    payload: WidgetUpdate,
    request: Request,
    team: TeamContext = Depends(require_team_auth),
) -> WidgetConfigResponse:
    service = _get_widget_service(request)
    item = service.update_widget(team.team_id, widget_id, payload)
    if item is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Widget not found")
    return item


@router.delete(
    "/v1/widgets/{widget_id}",
    response_model=DeleteResponse,
    summary="[Quản trị] Xóa widget",
    description="API quản trị (yêu cầu API key của team): xóa cấu hình widget theo `widget_id`.",
)
def delete_widget(
    widget_id: str,
    request: Request,
    team: TeamContext = Depends(require_team_auth),
) -> DeleteResponse:
    service = _get_widget_service(request)
    deleted = service.delete_widget(team.team_id, widget_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Widget not found")
    return DeleteResponse(deleted=True, id=widget_id)


@router.post(
    "/v1/widgets/{widget_id}/rotate-key",
    response_model=WidgetConfigResponse,
    summary="[Quản trị] Xoay widget key",
    description="API quản trị (yêu cầu API key của team): tạo `widget_key` mới cho widget và vô hiệu hóa key cũ.",
)
def rotate_widget_key(
    widget_id: str,
    request: Request,
    team: TeamContext = Depends(require_team_auth),
) -> WidgetConfigResponse:
    service = _get_widget_service(request)
    item = service.rotate_widget_key(team.team_id, widget_id)
    if item is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Widget not found")
    return item


@router.get(
    "/v1/widget/config",
    response_model=PublicWidgetConfigResponse,
    summary="[Công khai] Lấy cấu hình hiển thị widget",
    description="API công khai cho trình duyệt: trả về cấu hình giao diện đã lọc an toàn theo `X-Widget-Key` (hoặc query `widget_key`) và kiểm tra Origin.",
)
def get_public_widget_config(
    request: Request,
    widget_key: str | None = Query(default=None),
) -> PublicWidgetConfigResponse:
    _, config_dict, _ = _resolve_public_widget_from_request(request, widget_key)
    return PublicWidgetConfigResponse(**config_dict)


@router.post(
    "/v1/widget/chat",
    response_model=ChatResponse,
    summary="[Công khai] Gửi tin nhắn từ widget trình duyệt",
    description="API công khai cho trình duyệt: gửi câu hỏi của khách truy cập website tới Chatbot AI theo `X-Widget-Key`, có giới hạn tần suất theo IP.",
)
def public_widget_chat(
    payload: ChatRequest,
    request: Request,
    response: Response,
    widget_key: str | None = Query(default=None),
    session_token: str | None = Query(default=None),
) -> ChatResponse:
    validate_external_conversation_id(payload.conversation_id)
    resolved_team_id, _, resolved_key = _resolve_public_widget_from_request(request, widget_key)

    visitor_limiter: WidgetVisitorRateLimiter | None = getattr(
        request.app.state, "widget_visitor_rate_limiter", None
    )
    if visitor_limiter is not None:
        client_ip = request.client.host if request.client and request.client.host else "unknown"
        if not visitor_limiter.allow_visitor(resolved_key, client_ip):
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Widget visitor rate limit exceeded",
            )

    clean_user_id = payload.user_id.strip() or "anonymous"
    clean_conv_id = payload.conversation_id.strip()
    db: Database = request.app.state.db
    if clean_conv_id and db.has_any_messages(resolved_team_id, clean_user_id, clean_conv_id):
        _require_valid_visitor_token(
            request,
            team_id=resolved_team_id,
            user_id=clean_user_id,
            conversation_id=clean_conv_id,
            widget_key=resolved_key,
            session_token=session_token,
        )

    chat_service: ChatService = request.app.state.chat_service
    chat_resp = chat_service.chat(
        team_id=resolved_team_id,
        user_id=payload.user_id,
        conversation_id=payload.conversation_id,
        question=payload.question,
    )
    token_service: VisitorSessionTokenService = request.app.state.visitor_token_service
    signed_token = token_service.issue_token(
        team_id=resolved_team_id,
        user_id=chat_resp.user_id,
        conversation_id=chat_resp.conversation_id,
        channel="widget",
        widget_key=resolved_key,
    )
    chat_resp.session_token = signed_token
    response.headers["X-Visitor-Token"] = signed_token
    return chat_resp


@router.get(
    "/v1/widget/conversations/{conversation_id}",
    response_model=ConversationHistoryResponse,
    summary="[Công khai] Lịch sử chat trên widget",
    description="API công khai cho trình duyệt: lấy lại lịch sử tin nhắn của khách truy cập theo `conversation_id`, `user_id` và `X-Widget-Key`.",
)
def get_public_widget_conversation_history(
    conversation_id: str,
    request: Request,
    user_id: str = "anonymous",
    widget_key: str | None = Query(default=None),
    session_token: str | None = Query(default=None),
) -> ConversationHistoryResponse:
    validate_external_conversation_id(conversation_id)
    resolved_team_id, _, resolved_key = _resolve_public_widget_from_request(request, widget_key)
    clean_user_id = user_id.strip() or "anonymous"
    _require_valid_visitor_token(
        request,
        team_id=resolved_team_id,
        user_id=clean_user_id,
        conversation_id=conversation_id,
        widget_key=resolved_key,
        session_token=session_token,
    )
    db: Database = request.app.state.db
    rows = db.get_recent_messages(
        resolved_team_id,
        clean_user_id,
        conversation_id,
        limit=100,
    )
    messages = [
        ConversationMessage(
            role=row["role"],
            content=row["content"],
            created_at=row["created_at"],
        )
        for row in rows
    ]
    return ConversationHistoryResponse(
        team_id=resolved_team_id,
        user_id=clean_user_id,
        conversation_id=conversation_id,
        messages=messages,
    )


@router.get(
    "/widget/embed.js",
    summary="[Công khai] Tải script nhúng widget",
    description="API công khai cho trình duyệt: trả về tệp JavaScript Shadow DOM độc lập để nhúng chatbot vào website bất kỳ.",
)
def get_widget_embed_js(request: Request) -> Response:
    """Serve the standalone Shadow DOM embeddable widget script."""
    if not WIDGET_JS_PATH.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Widget embed script not found",
        )
    script_bytes = WIDGET_JS_PATH.read_bytes()
    etag = f'"{hashlib.sha256(script_bytes).hexdigest()[:16]}"'
    headers = {
        "Cache-Control": "public, max-age=300",
        "ETag": etag,
    }
    if_none_match = (request.headers.get("If-None-Match") or "").strip()
    if if_none_match == etag:
        return Response(status_code=status.HTTP_304_NOT_MODIFIED, headers=headers)
    return Response(
        content=script_bytes,
        media_type="application/javascript; charset=utf-8",
        headers=headers,
    )

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status

from app.auth import TeamContext, optional_team_auth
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
)
from app.services.chat_service import ChatService

router = APIRouter(prefix="/v1", tags=["Chat & Hội thoại"])


def _extract_visitor_token(request: Request, session_token: str | None = None) -> str:
    header_token = (request.headers.get("X-Visitor-Token") or "").strip()
    if header_token:
        return header_token
    return (session_token or "").strip()


def _require_valid_chat_visitor_token(
    request: Request,
    *,
    team_id: str,
    user_id: str,
    conversation_id: str,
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
        channel="chat",
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid visitor session token",
        )


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Gửi tin nhắn cho Chatbot AI",
    description="Gửi câu hỏi của người dùng tới Chatbot AI (hỗ trợ RAG, xử lý đơn hàng và chuyển tiếp nhân viên). Dùng tùy chọn API key để xác định team.",
)
def chat_endpoint(
    payload: ChatRequest,
    request: Request,
    response: Response,
    session_token: str | None = Query(default=None),
    team: TeamContext = Depends(optional_team_auth),
) -> ChatResponse:
    validate_external_conversation_id(payload.conversation_id)
    clean_user_id = payload.user_id.strip() or "anonymous"
    clean_conv_id = payload.conversation_id.strip()
    if not team.authenticated and clean_conv_id:
        db: Database = request.app.state.db
        if db.has_any_messages(team.team_id, clean_user_id, clean_conv_id):
            _require_valid_chat_visitor_token(
                request,
                team_id=team.team_id,
                user_id=clean_user_id,
                conversation_id=clean_conv_id,
                session_token=session_token,
            )

    chat_service: ChatService = request.app.state.chat_service
    chat_resp = chat_service.chat(
        team_id=team.team_id,
        user_id=payload.user_id,
        conversation_id=payload.conversation_id,
        question=payload.question,
    )
    token_service: VisitorSessionTokenService = request.app.state.visitor_token_service
    signed_token = token_service.issue_token(
        team_id=team.team_id,
        user_id=chat_resp.user_id,
        conversation_id=chat_resp.conversation_id,
        channel="chat",
    )
    chat_resp.session_token = signed_token
    response.headers["X-Visitor-Token"] = signed_token
    return chat_resp


@router.get(
    "/conversations/{conversation_id}",
    response_model=ConversationHistoryResponse,
    summary="Lấy lịch sử hội thoại",
    description="Tra cứu tối đa 100 tin nhắn gần nhất của một phiên hội thoại theo `conversation_id` và `user_id`.",
)
def get_conversation_history(
    conversation_id: str,
    request: Request,
    user_id: str = "anonymous",
    session_token: str | None = Query(default=None),
    team: TeamContext = Depends(optional_team_auth),
) -> ConversationHistoryResponse:
    validate_external_conversation_id(conversation_id)
    clean_user_id = user_id.strip() or "anonymous"
    if not team.authenticated:
        _require_valid_chat_visitor_token(
            request,
            team_id=team.team_id,
            user_id=clean_user_id,
            conversation_id=conversation_id,
            session_token=session_token,
        )
    db: Database = request.app.state.db
    rows = db.get_recent_messages(
        team.team_id,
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
        team_id=team.team_id,
        user_id=clean_user_id,
        conversation_id=conversation_id,
        messages=messages,
    )

# app/services/memory_service.py (or directly inside your background task module)
from app.models.conversation import UserMemory, MemoryStatus
from datetime import datetime
import uuid
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

async def upsert_user_memory(user_id: uuid.UUID, memory_data: dict, session: AsyncSession):
    statement = select(UserMemory).where(
        UserMemory.user_id == user_id, 
        UserMemory.key == memory_data["key"]
    )
    result = await session.exec(statement)
    existing_memory = result.first()

    if existing_memory:
        existing_memory.value = memory_data["value"]
        existing_memory.sensitivity_flag = memory_data["sensitivity_flag"]
        existing_memory.status = MemoryStatus.active
        existing_memory.updated_at = datetime.utcnow()
        session.add(existing_memory)
    else:
        new_memory = UserMemory(
            user_id=user_id,
            key=memory_data["key"],
            value=memory_data["value"],
            source="conversation",
            sensitivity_flag=memory_data["sensitivity_flag"],
            status=MemoryStatus.active
        )
        session.add(new_memory)
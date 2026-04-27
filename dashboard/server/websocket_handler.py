from typing import Dict, List, Set
from fastapi import WebSocket
import json


class WebSocketManager:
    def __init__(self, max_connections: int = 10):
        self.active_connections: List[WebSocket] = []
        self.max_connections = max_connections
        self.subscribers: Dict[str, Set[WebSocket]] = {}
    
    async def connect(self, websocket: WebSocket):
        if len(self.active_connections) >= self.max_connections:
            await websocket.close(code=1013, reason="Max connections reached")
            return
        
        await websocket.accept()
        self.active_connections.append(websocket)
        print(f"WebSocket connected. Total: {len(self.active_connections)}")
    
    async def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
        
        for metric, clients in self.subscribers.items():
            if websocket in clients:
                clients.remove(websocket)
        
        print(f"WebSocket disconnected. Total: {len(self.active_connections)}")
    
    async def send_personal_message(self, message: dict, websocket: WebSocket):
        try:
            await websocket.send_json(message)
        except Exception as e:
            print(f"Error sending message: {e}")
            await self.disconnect(websocket)
    
    async def broadcast(self, message: dict):
        disconnected = []
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception as e:
                print(f"Error broadcasting: {e}")
                disconnected.append(connection)
        
        for conn in disconnected:
            await self.disconnect(conn)
    
    def broadcast_event(self, event: str, payload: dict):
        import asyncio
        message = {"event": event, "payload": payload}
        asyncio.create_task(self.broadcast(message))
    
    async def subscribe(self, websocket: WebSocket, metric: str):
        if metric not in self.subscribers:
            self.subscribers[metric] = set()
        self.subscribers[metric].add(websocket)
    
    async def unsubscribe(self, websocket: WebSocket, metric: str):
        if metric in self.subscribers and websocket in self.subscribers[metric]:
            self.subscribers[metric].remove(websocket)

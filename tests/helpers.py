from mcp_holdfast.registry.model import ToolDef


def tool(server: str, name: str, description: str = "Does a thing.", **properties) -> ToolDef:
    schema = {"type": "object", "properties": properties}
    return ToolDef(server, {"name": name, "description": description, "inputSchema": schema})

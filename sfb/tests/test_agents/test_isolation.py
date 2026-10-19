"""Tests for isolation managers — DevIsolation, SandboxIsolation, ContainerIsolation."""
import pytest
from sfb.agents.isolation import (
    AgentProcess,
    ContainerIsolation,
    DevIsolation,
    DockerIsolation,
    SandboxIsolation,
)


class TestAgentProcess:
    def test_defaults(self):
        ap = AgentProcess(agent_id="a1", player_id="p1")
        assert ap.agent_id == "a1"
        assert ap.player_id == "p1"
        assert ap.process is None
        assert ap.container_id is None
        assert ap.started_at > 0
        assert ap.audit_log == []


class TestDevIsolation:
    @pytest.mark.asyncio
    async def test_start_no_command(self):
        """Start agent with no command (in-process mode)."""
        iso = DevIsolation()
        agent = await iso.start_agent({
            "agent_id": "test-1",
            "player_id": "p1",
        })
        assert agent.agent_id == "test-1"
        assert agent.process is None
        assert await iso.is_running("test-1")

    @pytest.mark.asyncio
    async def test_stop_agent(self):
        iso = DevIsolation()
        await iso.start_agent({
            "agent_id": "test-1",
            "player_id": "p1",
        })
        assert await iso.is_running("test-1")
        await iso.stop_agent("test-1")
        assert not await iso.is_running("test-1")

    @pytest.mark.asyncio
    async def test_stop_nonexistent(self):
        iso = DevIsolation()
        # Should not raise
        await iso.stop_agent("nonexistent")

    @pytest.mark.asyncio
    async def test_multiple_agents(self):
        iso = DevIsolation()
        await iso.start_agent({"agent_id": "a1", "player_id": "p1"})
        await iso.start_agent({"agent_id": "a2", "player_id": "p2"})
        assert len(iso.agents) == 2
        await iso.stop_agent("a1")
        assert len(iso.agents) == 1

    @pytest.mark.asyncio
    async def test_start_with_command(self):
        """Start agent with a real command (echo)."""
        iso = DevIsolation()
        agent = await iso.start_agent({
            "agent_id": "echo-1",
            "player_id": "p1",
            "command": ["echo", "hello"],
        })
        assert agent.process is not None
        # Wait for it to complete
        await agent.process.wait()
        assert not await iso.is_running("echo-1")


class TestSandboxIsolation:
    @pytest.mark.asyncio
    async def test_start_no_command(self):
        """Start sandboxed agent with no command (in-process mode)."""
        iso = SandboxIsolation()
        agent = await iso.start_agent({
            "agent_id": "sandbox-1",
            "player_id": "p1",
        })
        assert agent.agent_id == "sandbox-1"
        assert agent.process is None
        assert await iso.is_running("sandbox-1")
        assert len(agent.audit_log) == 1
        assert agent.audit_log[0]["isolation"] == "sandbox"

    @pytest.mark.asyncio
    async def test_stop_sandbox_agent(self):
        iso = SandboxIsolation()
        await iso.start_agent({
            "agent_id": "sandbox-1",
            "player_id": "p1",
        })
        await iso.stop_agent("sandbox-1")
        assert not await iso.is_running("sandbox-1")

    @pytest.mark.asyncio
    async def test_stop_nonexistent(self):
        iso = SandboxIsolation()
        await iso.stop_agent("nonexistent")

    @pytest.mark.asyncio
    async def test_agents_property(self):
        iso = SandboxIsolation()
        await iso.start_agent({"agent_id": "s1", "player_id": "p1"})
        assert len(iso.agents) == 1


class TestContainerIsolation:
    def test_backward_compat_alias(self):
        """DockerIsolation is an alias for ContainerIsolation."""
        assert DockerIsolation is ContainerIsolation

    def test_default_image(self):
        iso = ContainerIsolation()
        assert iso._image == "sfb-player:latest"

    def test_custom_image(self):
        iso = ContainerIsolation(image="my-image:v2")
        assert iso._image == "my-image:v2"

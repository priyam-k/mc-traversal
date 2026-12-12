package dev.priyam.traversal.client;

import com.google.gson.*;
import com.mojang.blaze3d.platform.InputConstants;
import dev.priyam.traversal.RLTraversal;
import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientLifecycleEvents;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.fabricmc.fabric.api.client.keymapping.v1.KeyMappingHelper;
import net.fabricmc.fabric.api.client.networking.v1.ClientPlayConnectionEvents;
import net.fabricmc.fabric.api.client.rendering.v1.hud.HudElementRegistry;
import net.minecraft.client.KeyMapping;
import net.minecraft.client.Minecraft;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Vec3i;
import net.minecraft.gizmos.GizmoStyle;
import net.minecraft.gizmos.Gizmos;
import net.minecraft.network.chat.Component;
import net.minecraft.tags.FluidTags;
import net.minecraft.util.ARGB;
import net.minecraft.util.Mth;
import net.minecraft.world.entity.player.Input;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.BlockHitResult;
import net.minecraft.world.phys.HitResult;
import org.jspecify.annotations.Nullable;
import org.slf4j.Logger;

import java.io.*;
import java.net.Socket;
import java.net.SocketTimeoutException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;


public class RLTraversalClient implements ClientModInitializer {

	public static final Logger LOGGER = RLTraversal.LOGGER;
	private static final KeyMapping.Category policyKeyCategory = KeyMapping.Category.register(RLTraversal.id("policy"));
	private static final KeyMapping.Category waypointKeyCategory = KeyMapping.Category.register(RLTraversal.id("waypoints"));

	private long tickCount = 0;
	private PolicyInput policyInput = null;
	private PolicyHud policyHud;

	private KeyMapping toggleInputKey;
	private KeyMapping lockPitchKey;
	private boolean pitchLocked = false;

	private int savedSprintWindow = 7;
	private boolean smoothPrevRot = false;
	private float prevYRot = 0;
	private float prevXRot = 0;

	private static final String SOCKET_IP = "127.0.0.1";
	private static final int SOCKET_PORT = 4242;
	private Socket policySocket;
	private BufferedReader policyIn;
	private BufferedWriter policyOut;

	private ArrayList<BlockPos> waypoints = new ArrayList<>();
	private int waypointReached = 0;
	private String waypointStatus = "";
	private boolean waypointsFromServer = false;
	private boolean exploreMode = false;
	private BlockPos goalWaypoint;
	private KeyMapping addWaypointKey;
	private KeyMapping removeWaypointKey;
	private KeyMapping removeLastWaypointKey;
	private KeyMapping clearWaypointsKey;
	private KeyMapping toggleServerWaypoints;
	private KeyMapping toggleExploreMode;



	/**
	 * Enable policy mode, including connecting to the policySocket and disabling double-tap sprint
	 * @param client: player client (used for sprint window options)
	 * @return `true` if policyMode successfully enabled, `false` if connection failed and policyMode not enabled
	 */
	private boolean enablePolicyMode(Minecraft client) {
		if (this.policyInput == null) {
			// policyInput not attached yet
			LOGGER.warn("Tried to enable policyMode but policyInput not attached yet");
			return false;
		} else if (this.policyInput.getPolicyModeEnabled()) {
			// policyMode already enabled, nothing to do
			LOGGER.info("tried to enable policyMode but was already enabled -- no-op");
			return true;
		}

		// connect to policy socket
		try {
			this.policySocket = new Socket(SOCKET_IP, SOCKET_PORT);
			this.policySocket.setSoTimeout(200);
			this.policyIn = new BufferedReader(
					new InputStreamReader(this.policySocket.getInputStream(), StandardCharsets.UTF_8)
			);
			this.policyOut = new BufferedWriter(
					new OutputStreamWriter(this.policySocket.getOutputStream(), StandardCharsets.UTF_8)
			);
        } catch (IOException e) {
			// return false if connection failed
            LOGGER.warn("Failed to open new socket when enabling policy mode: {}", e.getMessage());

			// close policySocket if it opened, but the BufferedReader/Writer steps failed
			if (this.policySocket != null) {
				try {
					this.policySocket.close();
				} catch (IOException ex) {
					// have to try/catch socket.close()...
				}
			}

			this.policySocket = null;
			this.policyIn = null;
			this.policyOut = null;
			return false;
        }


		// enable policy mode
		policyInput.setPolicyModeEnabled(true);

		// save sprintWindow and set to 0 to disable double-tap sprint for policy
		this.savedSprintWindow = client.options.sprintWindow().get();
		client.options.sprintWindow().set(0);

		// reset waypoint counter
		this.waypointReached = 0;

		// everything succeeded and policy mode is active!
		LOGGER.info("Enabled policy mode and connected to policySocket successfully!");
		return true;
	}

	/**
	 * Disable policy mode, including disconnecting from the policySocket and restoring double-tap sprint
	 * @param client: player client (used for sprint window options)
	 */
	private void disablePolicyMode(Minecraft client) {
		if (this.policyInput == null || !this.policyInput.getPolicyModeEnabled()) {
			// either policyInput not attached yet, or policyMode is already disabled
			LOGGER.debug("tried to disable policyMode but either policyInput not attached yet or policyMode already disabled");
			return;
		}

		// close socket
		if (this.policySocket != null) {
			try {
				this.policySocket.close();
			} catch (IOException e) {
				LOGGER.error("Failed to close non-null socket when disabling policy mode", e);
			} finally {
                this.policySocket = null;
				this.policyIn = null;
				this.policyOut = null;
            }
		} else {
			LOGGER.info("Strangely, policySocket was already null when attempting to disable policy mode");
		}

		// disable policy mode
		policyInput.setPolicyModeEnabled(false);

		// restore previous sprintWindow
		client.options.sprintWindow().set(this.savedSprintWindow);

		LOGGER.info("Disabled policy mode and closed socket!");
		playerLogChat("Policy mode disabled");
	}

	private @Nullable String doPolicyExchange(Minecraft client, String message) {
		// send/receive state/action to/from policy server
		try {
			// send state
			this.policyOut.write(message);
			this.policyOut.write("\n");
			this.policyOut.flush();

			// receive action
			String response = this.policyIn.readLine();

			if (response == null) {	// python closed the server connection
				LOGGER.info("Server connection closed, disabling policy mode");
				disablePolicyMode(client);
				return null;
			} else {
				return response;
			}
		} catch (SocketTimeoutException e) {
			// socket (python) too slow
			LOGGER.error("Policy server replied too slow, disabling: {}", e.getMessage());
			playerLogChat("Policy server replied too slow, disabling");
			disablePolicyMode(client);
			return null;
		} catch (IOException e) {
			// general IO error
			LOGGER.error("Error trying to read/write to policyOut, disabling policy mode", e);
			disablePolicyMode(client);
			return null;
		}
	}

	private @Nullable JsonObject getCurrentState(Minecraft client) {
		// make sure that everything's loaded
		if (client.player == null || client.level == null) {
			LOGGER.warn("Tried to get state when player or level was null, disabling policy");
			disablePolicyMode(client);
			return null;
		}

		// construct message with standard bits
		JsonObject message = new JsonObject();
		message.addProperty("x", client.player.getX());
		message.addProperty("y", client.player.getY());
		message.addProperty("z", client.player.getZ());
		message.addProperty("vx", client.player.getDeltaMovement().x);
		message.addProperty("vy", client.player.getDeltaMovement().y);
		message.addProperty("vz", client.player.getDeltaMovement().z);
		message.addProperty("yaw", client.player.getYRot());
		message.addProperty("pitch", client.player.getXRot());
		message.addProperty("onGround", client.player.onGround());
		message.addProperty("sprinting", client.player.isSprinting());
		message.addProperty("sneaking", client.player.isCrouching());
		message.addProperty("height", client.player.getBbHeight());

		// encode blocks as a string
		StringBuilder blocksEncoded = new StringBuilder(2000);
		final Vec3i blockGridMin = new Vec3i(-8, -3, -8);
		final Vec3i blockGridMax = new Vec3i(8, 4, 8);

		// use .betweenClosed(), where x moves fastest, then y then z
		// grid 8 blocks in either direction x/z and down 2 and up 3 blocks
		for (BlockPos b : BlockPos.betweenClosed(
				client.player.blockPosition().offset(blockGridMin),
				client.player.blockPosition().offset(blockGridMax)
		)) {
			// based on the blockState, either S=solid, L=lava, A=air
			BlockState state = client.level.getBlockState(b);
			if (state.isCollisionShapeFullBlock(client.level, b)) {
				blocksEncoded.append('S');
			} else if (state.getFluidState().is(FluidTags.LAVA)) {
				blocksEncoded.append('L');
			} else {
				blocksEncoded.append('A');
			}
		}

		// add blocks and related properties for convenience for policy server
		message.addProperty("blocks", blocksEncoded.toString());
		message.addProperty("originx", blockGridMin.getX());
		message.addProperty("originy", blockGridMin.getY());
		message.addProperty("originz", blockGridMin.getZ());
		// +1 for sizing for inclusive range
		message.addProperty("sizex", blockGridMax.subtract(blockGridMin).getX()+1);
		message.addProperty("sizey", blockGridMax.subtract(blockGridMin).getY()+1);
		message.addProperty("sizez", blockGridMax.subtract(blockGridMin).getZ()+1);

		return message;
	}

	/**
	 * Handles typical policy loop, including fetching the current client state,
	 * completing the policy exchange with the policy server, and setting the resulting action
	 * @param client Minecraft client
	 */
	private void policyLoop(Minecraft client) {
		// GET current state
		JsonObject stateMessage = getCurrentState(client);
		if (stateMessage == null) {
			return;
		}

		// add explore mode toggle
		stateMessage.addProperty("explore", exploreMode);

		// add info about server-side vs client-side waypoints
		stateMessage.addProperty("waypointsFromServer", waypointsFromServer);

		if (waypointsFromServer) {
			// add goal if exists
			if (goalWaypoint == null) {
				stateMessage.add("goal", null);
			} else {
				JsonArray inner = new JsonArray(3);
				inner.add(goalWaypoint.getX());
				inner.add(goalWaypoint.getY());
				inner.add(goalWaypoint.getZ());
				stateMessage.add("goal", inner);
			}
		} else {
			// add normal waypoints
			JsonArray waypointsJson = new JsonArray(waypoints.size());
			for (BlockPos p : waypoints) {
				JsonArray inner = new JsonArray(3);
				inner.add(p.getX());
				inner.add(p.getY());
				inner.add(p.getZ());
				waypointsJson.add(inner);
			}
			stateMessage.add("waypoints", waypointsJson);
		}


		// CONVERT state -> action via policy
		String actionResponse = doPolicyExchange(client, stateMessage.toString());
		if (actionResponse == null) {
			return;
		}

		// parse and SET action
		try {
			// normal action
			JsonObject reply = JsonParser.parseString(actionResponse).getAsJsonObject();
			this.policyInput.setPolicyInput(new Input(
					reply.get("forward").getAsBoolean(),
					reply.get("backward").getAsBoolean(),
					reply.get("left").getAsBoolean(),
					reply.get("right").getAsBoolean(),
					reply.get("jump").getAsBoolean(),
					reply.get("shift").getAsBoolean(),
					reply.get("sprint").getAsBoolean()
			));

			// get waypoint reached and status
			waypointReached = reply.get("reached").getAsInt();
			waypointStatus = reply.get("status").getAsString();

			// nothing more for it to do
			if (waypointStatus.equals("arrived")
					|| waypointStatus.equals("no goal")
					|| waypointStatus.equals("no way on from here")
					|| waypointStatus.equals("no waypoints")
			) {
				playerLogChat("Stopping policy: %s".formatted(waypointStatus));
				disablePolicyMode(client);
			}

			if (waypointsFromServer) {
				if (reply.has("waypoints")) {
					// load server-sent waypoints into this.waypoints
					JsonArray serverWP = reply.get("waypoints").getAsJsonArray();
					waypoints.clear();
					for (JsonElement wp : serverWP) {
						JsonArray coords = wp.getAsJsonArray();
						waypoints.add(new BlockPos(
								coords.get(0).getAsInt(),
								coords.get(1).getAsInt(),
								coords.get(2).getAsInt()
						));
					}
				} else {
					// expected waypoints from server but did not receive
					LOGGER.warn("Expected server to send waypoints but did not receive");
				}
			}

			// player rotation
			// save previous rotation vals for smooth rotation rendering
			this.prevXRot = client.player.getXRot();
			this.prevYRot = client.player.getYRot();
			this.smoothPrevRot = true;
			// set new rotation
			client.player.setYRot(client.player.getYRot() + reply.get("turn").getAsFloat());
			if (!pitchLocked) { // only set XRot (vertical rotation/pitch) if pitchLocked false
				client.player.setXRot(
						Mth.clamp(client.player.getXRot() + reply.get("look").getAsFloat(), -90, 90)
				);
			}
		} catch (JsonParseException e) {
			// malformed JSON
			LOGGER.error("Policy server sent malformed action JSON:", e);
			disablePolicyMode(client);
		} catch (NullPointerException e) {
			// likely a missing/malformed field
			LOGGER.error("Error parsing action JSON fields");
			disablePolicyMode(client);
		} catch (Exception e) {
            LOGGER.error("Error when trying to parse received action: ", e);
			disablePolicyMode(client);
        }

	}

	private void renderWaypoints(Minecraft client) {
		if (waypointsFromServer && goalWaypoint != null) {
			int goalColor = ARGB.color(150, 255, 0, 0);
			int goalTextColor = ARGB.color(130, 9, 9);
			Gizmos.cuboid(goalWaypoint, GizmoStyle.fill(goalColor));
			Gizmos.billboardTextOverBlock("Goal", goalWaypoint, 1, goalTextColor, 0.5f);
		}

		for (int i = 0; i < waypoints.size(); i++) {
			int color = ARGB.color(255,255,255);
			if (i < waypointReached) { // already completed
				color = ARGB.color(0, 255, 0);
			} else if (i == waypoints.size()-1) { // goal
				color = ARGB.color(252, 3, 236);
			} else if (i == waypointReached) { // next target
				color = ARGB.color(252,186,3);
			} else if (i == waypointReached +1) { // n+1 target
				color = ARGB.color(0,0,255);
			}
			Gizmos.cuboid(waypoints.get(i), GizmoStyle.stroke(color));
			Gizmos.billboardTextOverBlock(
					String.format("%d", i),
					waypoints.get(i),
					0,
					color,
					0.5f
			);
		}
	}

	private boolean addWaypoint(BlockPos pos) {
		// don't add waypoint if waypoint already exists
		if (waypoints.contains(pos)) {
			LOGGER.info("Tried to add waypoint but waypoint already exists here: {}", pos);
			return false;
		}
		// if server-sent waypoints, just maintain a single goal waypoint
		if (waypointsFromServer) {
			goalWaypoint = pos;
		} else {
			waypoints.add(pos);
		}
		return true;
	}

	private boolean removeWaypoint(BlockPos pos) {
		// try to remove waypoint
		if (waypoints.remove(pos)) {
			return true;
		} else {
			LOGGER.info("Tried to remove waypoint but none exists here: {}", pos);
			return false;
		}
	}

	public static void playerLogChat(String msg) {
		playerLogChat(Component.literal(msg));
	}

	public static void playerLogChat(Component msg) {
		Minecraft client = Minecraft.getInstance();
		if (client.player != null) {
			client.player.sendSystemMessage(
					msg
			);
		}
	}

	public static void playerLogBar(String msg) {
		playerLogBar(Component.literal(msg));
	}

	public static void playerLogBar(Component msg) {
		Minecraft client = Minecraft.getInstance();
		if (client.player != null) {
			client.player.sendOverlayMessage(
					msg
			);
		}
	}

	@Override
	public void onInitializeClient() {
		// This entrypoint is suitable for setting up client-specific logic, such as rendering.
		LOGGER.info("Hello fabric from client!");

		// register keybinds stuff
		toggleInputKey = KeyMappingHelper.registerKeyMapping(
				new KeyMapping("Toggle RL policy input", InputConstants.KEY_P, policyKeyCategory)
		);
		lockPitchKey = KeyMappingHelper.registerKeyMapping(
				new KeyMapping("Ignore policy pitch input", InputConstants.KEY_EQUALS, policyKeyCategory)
		);
		addWaypointKey = KeyMappingHelper.registerKeyMapping(
				new KeyMapping("Add policy waypoint", InputConstants.KEY_LBRACKET, waypointKeyCategory)
		);
		removeWaypointKey = KeyMappingHelper.registerKeyMapping(
				new KeyMapping("Remove policy waypoint", InputConstants.KEY_RBRACKET, waypointKeyCategory)
		);
		removeLastWaypointKey = KeyMappingHelper.registerKeyMapping(
				new KeyMapping("Remove last policy waypoint", InputConstants.KEY_MINUS, waypointKeyCategory)
		);
		clearWaypointsKey = KeyMappingHelper.registerKeyMapping(
				new KeyMapping("Clear policy waypoints", InputConstants.KEY_BACKSPACE, waypointKeyCategory)
		);
		toggleServerWaypoints = KeyMappingHelper.registerKeyMapping(
				new KeyMapping("Toggle server/client waypoints", InputConstants.KEY_BACKSLASH, waypointKeyCategory)
		);
		toggleExploreMode = KeyMappingHelper.registerKeyMapping(
				new KeyMapping("Toggle planner explore mode", InputConstants.KEY_APOSTROPHE, waypointKeyCategory)
		);

		// register HUD
		this.policyHud = new PolicyHud();
		HudElementRegistry.addLast(RLTraversal.id("policy_hud"), policyHud);

		// TODO add commands for all keybinds as well

		// event handler/listeners

		ClientPlayConnectionEvents.DISCONNECT.register(
				(listener, client) -> disablePolicyMode(client)
		);

		ClientLifecycleEvents.CLIENT_STOPPING.register(this::disablePolicyMode);

		ClientTickEvents.START_CLIENT_TICK.register(client -> {

			// first tick: initialize policyInput with the client options
			// by default, policy input is off
			if (this.policyInput == null) {
				this.policyInput = new PolicyInput(client.options, Input.EMPTY, false);
			}

			// HANDLE KEY PRESSES

			// toggle policy on/off
			while (toggleInputKey.consumeClick()) {
				if (policyInput.getPolicyModeEnabled()) {
					// falling edge -- turning off policy
					disablePolicyMode(client);
				} else {
					// rising edge -- turning on policy
					if (client.player != null && enablePolicyMode(client)) {
						playerLogChat("Policy mode enabled!");
					} else {
						playerLogChat("Failed to connect to policy server and enable policy mode");
					}
				}
			}

			// toggle pitch locked on/off
			while (lockPitchKey.consumeClick()) {
				pitchLocked = !pitchLocked;
				String msg;
				String keyName = KeyMappingHelper.getBoundKeyOf(lockPitchKey).getDisplayName().getString();
				if (pitchLocked) {
					// rising edge
					msg = "Ignoring policy pitch inputs, press `%s` to toggle".formatted(keyName);
				} else {
					// falling edge
					msg = "Using policy pitch inputs, press `%s` to toggle".formatted(keyName);
				}
				playerLogBar(msg);
			}

			// toggle serverside (planned) waypoints
			while (toggleServerWaypoints.consumeClick()) {
				waypointsFromServer = !waypointsFromServer;
				// set goalWaypoint to the last waypoint if exists, and clear remaining waypoints
				// do this only on rising edge, so we don't set goalWaypoint when waypoints come from client
				if (waypointsFromServer && !waypoints.isEmpty()) {
					goalWaypoint = waypoints.getLast();
					waypoints.clear();
				}
				// clear goalWaypoint on falling edge
				if (!waypointsFromServer) {
					goalWaypoint = null;
				}
				LOGGER.info("Toggled waypointsFromServer to {}", waypointsFromServer);
				if (waypointsFromServer) {
					playerLogChat("Using server-planned waypoints");
				} else {
					playerLogChat("Using client-set waypoints");
				}
			}

			// toggle explore mode
			while (toggleExploreMode.consumeClick()) {
				exploreMode = !exploreMode;
				if (exploreMode) {
					playerLogChat("Explore mode on");
				} else {
					playerLogChat("Explore mode off");
				}
			}

			// add waypoint
			while (addWaypointKey.consumeClick()) {
				// pick-block within 50 blocks, and only if its actually a block (not a miss)
				if (client.player != null
					&& client.level != null
					&& client.player.pick(100, 1, false) instanceof BlockHitResult b
					&& b.getType() == HitResult.Type.BLOCK
				) {
					BlockPos block = b.getBlockPos();
					BlockState state = client.level.getBlockState(block);

					// if selected block isn't a full block, check up to `maxChecks` blocks below it for a solid target
					// if we can't find a valid target after `maxChecks` attempts, tell the player and give up
					int nCheck = 0;
					final int maxChecks = 5;
					boolean tooManyTries = false;
					while (!state.isCollisionShapeFullBlock(client.level, block)) {
						state = client.level.getBlockState(block.below());
						block = block.below();
						nCheck++;

						if (nCheck >= maxChecks) {
							tooManyTries = true;
							playerLogBar(
									Component.literal("Select a full solid block to set a waypoint!")
											.withColor(ARGB.color(171, 24, 15))
							);
							break;
						}
					}

					if (!tooManyTries && addWaypoint(block)) {
						LOGGER.info("Added waypoint at {}", block);
						if (client.player != null) {
							String msg;
							if (waypointsFromServer) {
								msg = "Goal set to (%s)".formatted(block.toShortString());
 							} else {
								msg = "Waypoint %d added at (%s)".formatted(
										waypoints.size(),
										block.toShortString()
								);
							}
							playerLogBar(msg);
						}
					} else {
						LOGGER.info("Failed to add waypoint at {}", b.getBlockPos());
					}
				}
			}

			// remove waypoint
			while (removeWaypointKey.consumeClick()) {
				if (client.player != null
					&& client.player.pick(100, 1, false) instanceof BlockHitResult b
					&& b.getType() == HitResult.Type.BLOCK
				) {
					if (removeWaypoint(b.getBlockPos())) {
						LOGGER.info("Removed waypoint at {}", b.getBlockPos());
						if (client.player != null) {
							String msg = "Waypoint removed from (%s)".formatted(
									b.getBlockPos().toShortString()
							);
							playerLogBar(msg);
						}
					} else {
						LOGGER.info("Failed to remove waypoint at {}", b.getBlockPos());
					}
				}
			}

			// remove last waypoint
			while (removeLastWaypointKey.consumeClick()) {
				if (!waypoints.isEmpty()) {
					waypoints.removeLast();
					String msg = "Removed last waypoint (waypoint %d)".formatted(waypoints.size());
					LOGGER.info(msg);
					playerLogBar(msg);
				}
			}

			// clear waypoints
			while (clearWaypointsKey.consumeClick()) {
				this.waypoints.clear();
				this.goalWaypoint = null;
				LOGGER.info("Cleared all waypoints");
				playerLogBar("Cleared all waypoints!");
			}


			// render waypoints only if the level is generated
			if (client.level != null) {
				renderWaypoints(client);
			}

			// null check to wait until player is generated
			// so we don't try to attach in menu screen or similar when there's no player
			if (client.player != null && !client.isPaused()) {

				// if current ClientInput is not our PolicyInput, replace it
				// (by default it's a ClientInput, then initialized to KeyboardInput,
				// 		we want to replace with our own)
				if (client.player.input != this.policyInput) {
					client.player.input = this.policyInput;
					LOGGER.info("re-attached PolicyInput to client.player.input");
				}

				// if the input is supposed to be coming from the policy
				if (policyInput.getPolicyModeEnabled()) {
					// arbitrary logging
					if (this.tickCount % 20 == 0) {
						LOGGER.info("tickCount:{}, pos:{}", this.tickCount, client.player.position());
					}

					policyLoop(client);

					String overlayMsg;
					if (pitchLocked) {
						overlayMsg = "Waypoint %d of %d - pitch locked - %s".formatted(waypointReached, waypoints.size(), waypointStatus);
					} else {
						overlayMsg = "Waypoint %d of %d - %s".formatted(waypointReached, waypoints.size(), waypointStatus);
					}
					playerLogBar(overlayMsg);
				}

				// increment tick-count (only if player exists and client not paused)
				// so that we only count ticks when game advances
				// (this includes the death screen btw!!!)
				this.tickCount++;

			}

		});

		ClientTickEvents.END_CLIENT_TICK.register(client -> {
			// set previous rotation values so renderer can smooth rotation
			if (this.smoothPrevRot && client.player != null) {
				client.player.xRotO = this.prevXRot;
				client.player.yRotO = this.prevYRot;
				this.smoothPrevRot = false;
			}
		});

	}


}
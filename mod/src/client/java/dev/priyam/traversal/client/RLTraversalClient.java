package dev.priyam.traversal.client;

import com.google.gson.JsonObject;
import com.google.gson.JsonParseException;
import com.google.gson.JsonParser;
import com.mojang.blaze3d.platform.InputConstants;
import dev.priyam.traversal.RLTraversal;
import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientLifecycleEvents;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.fabricmc.fabric.api.client.keymapping.v1.KeyMappingHelper;
import net.fabricmc.fabric.api.client.networking.v1.ClientPlayConnectionEvents;
import net.minecraft.client.KeyMapping;
import net.minecraft.client.Minecraft;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Vec3i;
import net.minecraft.tags.FluidTags;
import net.minecraft.util.Mth;
import net.minecraft.world.entity.player.Input;
import net.minecraft.world.level.block.state.BlockState;
import org.slf4j.Logger;

import java.io.*;
import java.net.Socket;
import java.net.SocketTimeoutException;
import java.nio.charset.StandardCharsets;


public class RLTraversalClient implements ClientModInitializer {

	public static final Logger LOGGER = RLTraversal.LOGGER;
	private long tickCount = 0;
	private PolicyInput policyInput = null;
	private KeyMapping toggleInput;

	private int savedSprintWindow = 7;
	private boolean smoothPrevRot = false;
	private float prevYRot = 0;
	private float prevXRot = 0;

	private static final String SOCKET_IP = "127.0.0.1";
	private static final int SOCKET_PORT = 4242;
	private Socket policySocket;
	private BufferedReader policyIn;
	private BufferedWriter policyOut;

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
	}

	private String doPolicyExchange(Minecraft client, String message) {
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
			disablePolicyMode(client);
			return null;
		} catch (IOException e) {
			// general IO error
			LOGGER.error("Error trying to read/write to policyOut, disabling policy mode", e);
			disablePolicyMode(client);
			return null;
		}
	}

	private JsonObject getCurrentState(Minecraft client) {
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

	private void policyLoop(Minecraft client) {
		// GET current state
		JsonObject stateMessage = getCurrentState(client);
		if (stateMessage == null) {
			return;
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

			// player rotation
			// save previous rotation vals for smooth rotation rendering
			this.prevXRot = client.player.getXRot();
			this.prevYRot = client.player.getYRot();
			this.smoothPrevRot = true;
			// set new rotation
			client.player.setXRot(
					Mth.clamp(client.player.getXRot() + reply.get("look").getAsFloat(), -90, 90)
			);
			client.player.setYRot(client.player.getYRot() + reply.get("turn").getAsFloat());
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

	@Override
	public void onInitializeClient() {
		// This entrypoint is suitable for setting up client-specific logic, such as rendering.
		LOGGER.info("Hello fabric from client!");

		toggleInput = KeyMappingHelper.registerKeyMapping(
				new KeyMapping("Toggle RL policy input", InputConstants.KEY_P, KeyMapping.Category.MISC)
		);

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

			// toggle policy on/off
			while (toggleInput.consumeClick()) {
				if (policyInput.getPolicyModeEnabled()) {
					// falling edge -- turning off policy
					disablePolicyMode(client);
				} else {
					// rising edge -- turning on policy

					if (!enablePolicyMode(client)) {
//						LOGGER.error("Failed to connect to policySocket and enable policy mode");
						// TODO give player warning here
						LOGGER.info("this is a message that is sent to the player that policySocket connect failed");

					}
				}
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
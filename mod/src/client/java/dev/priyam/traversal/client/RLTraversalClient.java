package dev.priyam.traversal.client;

import com.mojang.blaze3d.platform.InputConstants;
import dev.priyam.traversal.RLTraversal;
import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.fabricmc.fabric.api.client.keymapping.v1.KeyMappingHelper;
import net.minecraft.client.KeyMapping;
import net.minecraft.world.entity.player.Input;
import org.slf4j.Logger;


public class RLTraversalClient implements ClientModInitializer {

	public static final Logger LOGGER = RLTraversal.LOGGER;
	private long tickCount = 0;
	private PolicyInput policyInput = null;
	private KeyMapping toggleInput;

	private int savedSprintWindow = 7;

	@Override
	public void onInitializeClient() {
		// This entrypoint is suitable for setting up client-specific logic, such as rendering.
		LOGGER.info("Hello fabric from client!");

		toggleInput = KeyMappingHelper.registerKeyMapping(
				new KeyMapping("Toggle RL policy input", InputConstants.KEY_P, KeyMapping.Category.MISC)
		);

		ClientTickEvents.START_CLIENT_TICK.register(client -> {

			// first tick: initialize policyInput with the client options
			// by default, policy input is off
			if (this.policyInput == null) {
				this.policyInput = new PolicyInput(client.options, Input.EMPTY, false);
			}

			// toggle policy on/off
			while (toggleInput.consumeClick()) {
				policyInput.setInputFromPolicy(!policyInput.getInputFromPolicy());

				// save/reload savedSprintWindow option if InputFromPolicy toggled on/off
				// set to 0 if InputFromPolicy to prevent double tap W to start sprint
				if (policyInput.getInputFromPolicy()) {
					this.savedSprintWindow = client.options.sprintWindow().get();
					client.options.sprintWindow().set(0);
				} else {
					client.options.sprintWindow().set(this.savedSprintWindow);
				}
			}

			// null check to wait until player is generated
			// so we don't try to attach in menu screen or similar when there's no player
			if (client.player != null && !client.isPaused()) {

				// if current ClientInput is not our PolicyInput, replace it
				// (by default its a ClientInput, then initialized to KeyboardInput,
				// 		we want to replace with our own)
				if (client.player.input != this.policyInput) {
					client.player.input = this.policyInput;
					LOGGER.info("re-attached PolicyInput to client.player.input");
				}

				// if the input is supposed to be coming from the policy
				if (policyInput.getInputFromPolicy()) {
					// GET STATE
					if (this.tickCount % 20 == 0) {
						LOGGER.info("tickCount:{}, pos:{}", this.tickCount, client.player.position());
					}

					// do policy stuff
					// state -> action

					// SET ACTION
					this.policyInput.setPolicyInput(new Input(
							true,
							false,
							false,
							client.options.keyRight.isDown(),
							client.options.keyJump.isDown(),
							false,
							true
					));
				}

				// incremenet tick-count (only if player exists and client not paused)
				// so that we only count ticks when game advances
				this.tickCount++;

			}

		});

	}
}
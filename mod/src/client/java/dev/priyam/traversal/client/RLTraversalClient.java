package dev.priyam.traversal.client;

import dev.priyam.traversal.RLTraversal;
import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.minecraft.client.player.KeyboardInput;
import net.minecraft.world.entity.player.Input;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

public class RLTraversalClient implements ClientModInitializer {

	public static final Logger LOGGER = RLTraversal.LOGGER;
	private long tickCount = 0;
	private PolicyInput policyInput = null;

	@Override
	public void onInitializeClient() {
		// This entrypoint is suitable for setting up client-specific logic, such as rendering.
		LOGGER.info("Hello fabric from client!");

		ClientTickEvents.START_CLIENT_TICK.register(client -> {

			// first tick: initialize policyInput with the client options
			if (this.policyInput == null) {
				this.policyInput = new PolicyInput(client.options, Input.EMPTY, true);
			}

			// null check to wait until player is generated
			// so we don't try to attach in menu screen or similar when there's no player
			if (client.player != null && !client.isPaused()) {

				// if current ClientInput is not our PolicyInput, replace it
				// (by default its a ClientInput, then initialized to KeyboardInput,
				// 		we want to replace with our own)
				if (client.player.input != this.policyInput) {
					client.player.input = this.policyInput;
				}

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

			this.tickCount++;


		});
	}
}
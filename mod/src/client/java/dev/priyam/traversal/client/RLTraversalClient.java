package dev.priyam.traversal.client;

import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.minecraft.client.player.KeyboardInput;
import net.minecraft.world.entity.player.Input;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

public class RLTraversalClient implements ClientModInitializer {

	public static final String MOD_ID = "rl-traversal-client";
	public static final Logger LOGGER = LoggerFactory.getLogger(MOD_ID);
	public long tickCount = 0;
//	public Input policyInput;

	@Override
	public void onInitializeClient() {
		// This entrypoint is suitable for setting up client-specific logic, such as rendering.
		LOGGER.info("Hello fabric from client!");

		ClientTickEvents.START_CLIENT_TICK.register(client -> {
			if (client.player != null && this.tickCount %20 == 0) {
				LOGGER.info("tickCount:{}, pos:{}", this.tickCount, client.player.position());
			}
			this.tickCount++;

			if (client.player != null) {
				if (client.player.input instanceof KeyboardInput) {
					// standard game input, not our overriden one
					client.player.input = new PolicyInput(client.options);
				}
			}

		});
	}
}
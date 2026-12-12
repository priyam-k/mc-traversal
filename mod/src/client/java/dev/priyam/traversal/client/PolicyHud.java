package dev.priyam.traversal.client;

import net.fabricmc.fabric.api.client.rendering.v1.hud.HudElement;
import net.minecraft.client.DeltaTracker;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.GuiGraphicsExtractor;
import net.minecraft.client.player.ClientInput;
import net.minecraft.client.player.LocalPlayer;
import net.minecraft.util.ARGB;
import net.minecraft.world.entity.player.Input;

public class PolicyHud implements HudElement {

    private PolicyInput input;
    int boxW = 100;
    int boxH = 50;
    double keyPerc = 50; // percentage of box width taken up by keys

    public PolicyInput getInput() {
        return input;
    }

    public void setInput(PolicyInput input) {
        this.input = input;
    }

    private void renderKeys(GuiGraphicsExtractor graphics) {
        // dimensions autogen by my layout engine

        // inputs
        int W = graphics.guiWidth();
        int H = graphics.guiHeight();
        float keyPad = 5;
        float keyGap = 3;
        int keyColor = ARGB.color(150,79, 79, 79);
        int keyPressedColor = ARGB.color(150,140, 140, 140);

        float gx1 = (float) (W - 10 - boxW + keyPerc*boxW/100);

        float grid1_x0 = W - 10 - boxW;
        float grid1_y0 = H - 10 - boxH;
        float grid1_x1 = gx1;
        float grid1_y1 = H + 24 - boxH;
        float grid1_cellW = (gx1 - W + 10 + boxW - 2*keyPad - 2*keyGap)/3;
        float grid1_cellH = 17 - keyPad - keyGap/2;
        java.util.function.IntFunction<Float> grid1_cellX = (i) -> W - 10 - boxW + keyPad + i*(grid1_cellW + keyGap);
        java.util.function.IntFunction<Float> grid1_cellY = (j) -> H - 10 - boxH + keyPad + j*(grid1_cellH + keyGap);

        float shift_x0 = W - 10 - boxW + keyPad;
        float shift_y0 = grid1_y1;
        float shift_x1 = (W - 10 - boxW + gx1 - keyGap)/2;
        float shift_y1 = H - 10 - keyPad;

        float jump_x0 = (keyGap + gx1 + W - 10 - boxW)/2;
        float jump_y0 = grid1_y1;
        float jump_x1 = gx1 - keyPad;
        float jump_y1 = H - 10 - keyPad;

        float keyA_x0 = grid1_cellX.apply(0);
        float keyA_y0 = grid1_cellY.apply(1);
        float keyA_x1 = grid1_cellX.apply(0) + grid1_cellW;
        float keyA_y1 = grid1_cellY.apply(1) + grid1_cellH;

        float keyS_x0 = grid1_cellX.apply(1);
        float keyS_y0 = grid1_cellY.apply(1);
        float keyS_x1 = grid1_cellX.apply(1) + grid1_cellW;
        float keyS_y1 = grid1_cellY.apply(1) + grid1_cellH;

        float keyD_x0 = grid1_cellX.apply(2);
        float keyD_y0 = grid1_cellY.apply(1);
        float keyD_x1 = grid1_cellX.apply(2) + grid1_cellW;
        float keyD_y1 = grid1_cellY.apply(1) + grid1_cellH;

        float keyW_x0 = grid1_cellX.apply(1);
        float keyW_y0 = grid1_cellY.apply(0);
        float keyW_x1 = grid1_x0 + grid1_x1 - grid1_cellX.apply(1);
        float keyW_y1 = grid1_cellY.apply(0) + grid1_cellH;

        float sprint_x0 = grid1_cellX.apply(0);
        float sprint_y0 = grid1_cellY.apply(0);
        float sprint_x1 = grid1_cellX.apply(0) + grid1_cellW;
        float sprint_y1 = grid1_cellY.apply(0) + grid1_cellH;


        boolean keyW = false;
        boolean keyA = false;
        boolean keyS = false;
        boolean keyD = false;
        boolean sprint = false;
        boolean shift = false;
        boolean jump = false;
        if (Minecraft.getInstance().player != null) {
            Input keyPresses = Minecraft.getInstance().player.input.keyPresses;
            keyW = keyPresses.forward();
            keyA = keyPresses.left();
            keyS = keyPresses.backward();;
            keyD = keyPresses.right();
            sprint = keyPresses.sprint();
            shift = keyPresses.shift();
            jump = keyPresses.jump();
        }

        fill(graphics, keyW_x0, keyW_y0, keyW_x1, keyW_y1, keyW ? keyPressedColor : keyColor);
        fill(graphics, keyA_x0, keyA_y0, keyA_x1, keyA_y1, keyA ? keyPressedColor : keyColor);
        fill(graphics, keyS_x0, keyS_y0, keyS_x1, keyS_y1, keyS ? keyPressedColor : keyColor);
        fill(graphics, keyD_x0, keyD_y0, keyD_x1, keyD_y1, keyD ? keyPressedColor : keyColor);
        fill(graphics, sprint_x0, sprint_y0, sprint_x1, sprint_y1, sprint ? keyPressedColor : keyColor);
        fill(graphics, shift_x0, shift_y0, shift_x1, shift_y1, shift ? keyPressedColor : keyColor);
        fill(graphics, jump_x0, jump_y0, jump_x1, jump_y1, jump ? keyPressedColor : keyColor);
    }

    /**
     * graphics.fill for a rectangle to round floats to ints
     * makes it easier to use my layout engine without casting
     */
    private static void fill(GuiGraphicsExtractor graphics, float x0, float y0, float x1, float y1, int color) {
        graphics.fill(Math.round(x0), Math.round(y0), Math.round(x1), Math.round(y1), color);
    }

    private void renderMouse(GuiGraphicsExtractor graphics) {
        float xRot = 0;
        float yRot = 0;
        if (Minecraft.getInstance().player != null) {
            LocalPlayer player = Minecraft.getInstance().player;
            xRot = player.getXRot();
            yRot = player.getYRot();
        }
    }

    @Override
    public void extractRenderState(GuiGraphicsExtractor graphics, DeltaTracker deltaTracker) {

        int width = graphics.guiWidth();
        int height = graphics.guiHeight();
        graphics.fill(width-boxW-10, height-boxH-10, width-10, height-10, -1);
        renderKeys(graphics);
    }
}
